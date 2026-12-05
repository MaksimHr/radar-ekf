#ifndef RADAR_EKF_JPDA_HPP
#define RADAR_EKF_JPDA_HPP

#include <radar_ekf/radar_ekf.hpp>
#include <radar_ekf/imm.hpp>
#include <radar_ekf/gating.hpp>
#include <Eigen/Dense>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <unordered_map>

namespace radar_ekf {

// ============================================================================
// JPDA (Joint Probabilistic Data Association) with Clustering
// ============================================================================

/// Single measurement with metadata
struct MeasurementData {
    Measurement z;           // Polar measurement [az, range, el]
    double timestamp = 0;    // Timestamp
    int sensor_id = 0;       // Sensor identifier
    bool validated = true;   // Validation gate passed
};

/// Track state for JPDA (wraps EKF/IMM)
struct JPDATrack {
    int id = -1;
    RadarEKF ekf;            // Can be replaced with IMMFilter
    bool initialized = false;
    int coast_cycles = 0;    // Cycles without update
    int hit_count = 0;       // Total measurement updates
    double last_update_time = 0;
    
    // Gate reference (shared or per-track)
    std::shared_ptr<Gate> gate;
    
    // For clustering
    Eigen::Vector3d predicted_position() const {
        return ekf.position();
    }
    
    double predicted_range() const {
        return ekf.predictedMeasurement()(1);
    }
};

/// Association hypothesis for JPDA
struct AssociationHypothesis {
    int track_id = -1;
    int meas_id = -1;  // -1 = missed detection
    double probability = 0.0;
    double likelihood = 0.0;
};

/// Gate for validation
struct ValidationGate {
    double gamma = 9.21;  // 99% chi-square for 3 DOF
    double gate_threshold = 9.21;  // squared Mahalanobis distance

    bool inGate(const Measurement& z, const Measurement& z_pred, const MeasCovariance& S) const {
        Measurement y = z - z_pred;
        y(0) = std::atan2(std::sin(y(0)), std::cos(y(0)));  // Normalize azimuth
        y(2) = std::max(-M_PI/2, std::min(M_PI/2, y(2)));   // Normalize elevation
        double d2 = y.transpose() * S.inverse() * y;
        return d2 <= gate_threshold;
    }

    double mahalanobisDistance(const Measurement& z, const Measurement& z_pred, const MeasCovariance& S) const {
        Measurement y = z - z_pred;
        y(0) = std::atan2(std::sin(y(0)), std::cos(y(0)));
        y(2) = std::max(-M_PI/2, std::min(M_PI/2, y(2)));
        return std::sqrt(y.transpose() * S.inverse() * y);
    }
};

/// Clustering for JPDA - groups tracks and measurements that interact
struct JPDACluster {
    std::vector<int> track_indices;    // Indices into track array
    std::vector<int> meas_indices;     // Indices into measurement array
    std::vector<AssociationHypothesis> hypotheses;
};

/// JPDA Configuration
struct JPDAConfig {
    // Detection/false alarm parameters
    double Pd = 0.9;           // Probability of detection
    double Pg = 0.99;          // Gate probability
    double lambda_fa = 1e-6;   // False alarm density (per unit volume)
    double lambda_nt = 0.0;    // New track density (per unit volume)

    // Validation gate - use modular Gate interface
    std::shared_ptr<Gate> gate = std::make_shared<EllipticalGate>(0.99);

    // Track management
    int min_hits_for_confirm = 3;    // Min hits to confirm track
    int max_coast_cycles = 5;        // Max missed detections before delete
    int max_tracks = 1000;           // Max concurrent tracks

    // Clustering
    double cluster_merge_threshold = 500.0;  // Merge clusters if tracks within this range (m)
    bool use_clustering = true;

    // JPDA approximation
    int max_hypotheses_per_cluster = 1000;  // Cap hypotheses to avoid explosion
    double hypothesis_prob_threshold = 1e-6; // Prune low-prob hypotheses

    static JPDAConfig defaults() { return JPDAConfig{}; }
};

/// JPDA Tracker with Clustering
class JPDATracker {
public:
    explicit JPDATracker(const JPDAConfig& cfg = JPDAConfig::defaults())
        : cfg_(cfg), next_track_id_(0) {}

    /// Process a batch of measurements at given timestamp
    void process(const std::vector<MeasurementData>& measurements, double timestamp) {
        if (measurements.empty()) {
            // Only predict for all tracks
            predictAll(timestamp);
            manageTracks();
            return;
        }

        // 1. Predict all tracks to current timestamp
        predictAll(timestamp);

        // 2. Validation gating - compute which measurements fall in which track gates
        std::vector<std::vector<int>> track_to_meas(tracks_.size());
        std::vector<std::vector<int>> meas_to_track(measurements.size());

        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            if (!tracks_[ti].initialized) continue;

            Measurement z_pred = tracks_[ti].ekf.predictedMeasurement();
            Eigen::Matrix<double, 3, 6> H = jacobianH(tracks_[ti].ekf.state());
            MeasCovariance R = MeasurementNoise().R();
            Covariance P = tracks_[ti].ekf.covariance();
            MeasCovariance S = H * P * H.transpose() + R;

            // Use modular gate interface
            Gate* gate = tracks_[ti].gate ? tracks_[ti].gate.get() : cfg_.gate.get();
            
            for (size_t mi = 0; mi < measurements.size(); ++mi) {
                GateResult result = gate->check(measurements[mi].z, z_pred, S);
                if (result.in_gate) {
                    track_to_meas[ti].push_back(mi);
                    meas_to_track[mi].push_back(ti);
                }
            }
        }

        // 3. Form clusters
        std::vector<JPDACluster> clusters;
        if (cfg_.use_clustering) {
            clusters = formClusters(track_to_meas, meas_to_track);
        } else {
            // Single cluster with all tracks/measurements
            JPDACluster cluster;
            for (size_t ti = 0; ti < tracks_.size(); ++ti) if (tracks_[ti].initialized) cluster.track_indices.push_back(ti);
            for (size_t mi = 0; mi < measurements.size(); ++mi) cluster.meas_indices.push_back(mi);
            clusters.push_back(cluster);
        }

        // 4. Process each cluster independently
        for (auto& cluster : clusters) {
            processCluster(cluster, measurements, timestamp);
        }

        // 5. Update track states with combined estimates
        updateTracksFromClusters(clusters, measurements);

        // 6. Initiate new tracks from unassociated measurements
        initiateNewTracks(measurements, timestamp, meas_to_track);

        // 7. Track management (delete lost tracks, confirm tentative)
        manageTracks();
    }

    /// Get confirmed tracks
    [[nodiscard]] std::vector<JPDATrack> confirmedTracks() const {
        std::vector<JPDATrack> result;
        for (const auto& t : tracks_) {
            if (t.initialized && t.hit_count >= cfg_.min_hits_for_confirm) {
                result.push_back(t);
            }
        }
        return result;
    }

    /// Get all tracks (including tentative)
    [[nodiscard]] const std::vector<JPDATrack>& allTracks() const { return tracks_; }

    /// Get track by ID
    [[nodiscard]] const JPDATrack* getTrack(int id) const {
        for (const auto& t : tracks_) if (t.id == id) return &t;
        return nullptr;
    }

private:
    // Predict all tracks to timestamp
    void predictAll(double timestamp) {
        for (auto& track : tracks_) {
            if (track.initialized) {
                track.ekf.predict(timestamp);
                track.coast_cycles++;
            }
        }
    }

    // Form clusters using connected components
    std::vector<JPDACluster> formClusters(
        const std::vector<std::vector<int>>& track_to_meas,
        const std::vector<std::vector<int>>& meas_to_track) {

        std::vector<JPDACluster> clusters;
        std::vector<bool> track_used(tracks_.size(), false);
        std::vector<bool> meas_used(meas_to_track.size(), false);

        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            if (!tracks_[ti].initialized || track_used[ti] || track_to_meas[ti].empty()) continue;

            JPDACluster cluster;
            std::vector<int> track_queue = {static_cast<int>(ti)};
            std::vector<int> meas_queue;

            track_used[ti] = true;

            // BFS to find connected component
            size_t q_head = 0;
            while (q_head < track_queue.size()) {
                int t_idx = track_queue[q_head++];
                cluster.track_indices.push_back(t_idx);

                for (int m_idx : track_to_meas[t_idx]) {
                    if (!meas_used[m_idx]) {
                        meas_used[m_idx] = true;
                        meas_queue.push_back(m_idx);
                        cluster.meas_indices.push_back(m_idx);

                        // Add connected tracks
                        for (int t2 : meas_to_track[m_idx]) {
                            if (!track_used[t2] && tracks_[t2].initialized) {
                                track_used[t2] = true;
                                track_queue.push_back(t2);
                            }
                        }
                    }
                }
            }

            // Also add tracks that are spatially close to this cluster (merge nearby clusters)
            mergeNearbyTracks(cluster);

            if (!cluster.track_indices.empty() || !cluster.meas_indices.empty()) {
                clusters.push_back(std::move(cluster));
            }
        }

        // Add unassociated measurements as single-measurement clusters
        for (size_t mi = 0; mi < meas_to_track.size(); ++mi) {
            if (!meas_used[mi]) {
                JPDACluster cluster;
                cluster.meas_indices.push_back(static_cast<int>(mi));
                clusters.push_back(std::move(cluster));
            }
        }

        return clusters;
    }

    // Merge tracks that are spatially close to existing cluster
    void mergeNearbyTracks(JPDACluster& cluster) {
        if (cluster.track_indices.empty()) return;

        // Compute cluster centroid
        Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
        for (int ti : cluster.track_indices) {
            centroid += tracks_[ti].predicted_position();
        }
        centroid /= cluster.track_indices.size();

        // Check all other tracks - use nearest track distance instead of centroid
        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            if (!tracks_[ti].initialized) continue;
            if (std::find(cluster.track_indices.begin(), cluster.track_indices.end(), ti) != cluster.track_indices.end()) continue;

            // Find minimum distance to any track in cluster
            double min_dist = std::numeric_limits<double>::infinity();
            for (int cti : cluster.track_indices) {
                double dist = (tracks_[ti].predicted_position() - tracks_[cti].predicted_position()).norm();
                min_dist = std::min(min_dist, dist);
            }
            if (min_dist < cfg_.cluster_merge_threshold) {
                cluster.track_indices.push_back(ti);
            }
        }
    }

    // Process a single cluster with JPDA
    void processCluster(JPDACluster& cluster,
                        const std::vector<MeasurementData>& measurements,
                        double timestamp) {
        if (cluster.track_indices.empty()) return;

        int n_tracks = cluster.track_indices.size();
        int n_meas = cluster.meas_indices.size();

        // For each track, compute likelihood for each measurement + missed detection
        std::vector<std::vector<double>> likelihoods(n_tracks, std::vector<double>(n_meas + 1, 0));

        for (int ti_idx = 0; ti_idx < n_tracks; ++ti_idx) {
            int ti = cluster.track_indices[ti_idx];
            JPDATrack& track = tracks_[ti];

            // Predicted measurement and innovation covariance
            Measurement z_pred = track.ekf.predictedMeasurement();
            Eigen::Matrix<double, 3, 6> H = jacobianH(track.ekf.state());
            MeasCovariance R = MeasurementNoise().R();  // Default meas noise
            MeasCovariance S = H * track.ekf.covariance() * H.transpose() + R;

            // Likelihood for each measurement
            for (int mi_idx = 0; mi_idx < n_meas; ++mi_idx) {
                int mi = cluster.meas_indices[mi_idx];
                const Measurement& z = measurements[mi].z;

                Measurement y = z - z_pred;
                y(0) = std::atan2(std::sin(y(0)), std::cos(y(0)));
                y(2) = std::max(-M_PI/2, std::min(M_PI/2, y(2)));
                
                // Use modular gate interface
                Gate* gate = tracks_[cluster.track_indices[ti_idx]].gate ? 
                    tracks_[cluster.track_indices[ti_idx]].gate.get() : cfg_.gate.get();
                GateResult gate_result = gate->check(z, z_pred, S);
                
                double d2 = gate_result.distance;
                double det_S = S.determinant();
                
                if (det_S > 0 && gate_result.in_gate) {
                    likelihoods[ti_idx][mi_idx] = std::exp(-0.5 * d2) / std::sqrt(std::pow(2*M_PI, 3) * det_S);
                } else {
                    likelihoods[ti_idx][mi_idx] = 0;
                }
            }

            // Missed detection likelihood
            likelihoods[ti_idx][n_meas] = 1.0 - cfg_.Pd;
        }

        // Generate all feasible joint association hypotheses
        cluster.hypotheses = generateHypotheses(cluster, likelihoods, n_tracks, n_meas);

        // Compute hypothesis probabilities (normalize)
        double total_prob = 0;
        for (auto& h : cluster.hypotheses) {
            total_prob += h.probability;
        }
        if (total_prob > 0) {
            for (auto& h : cluster.hypotheses) {
                h.probability /= total_prob;
            }
        }
    }

    // Generate joint association hypotheses for cluster
    std::vector<AssociationHypothesis> generateHypotheses(
        const JPDACluster& cluster,
        const std::vector<std::vector<double>>& likelihoods,
        int n_tracks, int n_meas) {

        std::vector<AssociationHypothesis> hypotheses;

        // Use Murty's algorithm or simple enumeration for small clusters
        // For larger clusters, use JPDA approximation (marginal probabilities)

        if (n_tracks <= 3 && n_meas <= 5) {
            // Exact enumeration of all valid associations
            enumerateHypothesesExact(cluster, likelihoods, hypotheses, n_tracks, n_meas);
        } else {
            // Approximate: compute marginal association probabilities per track
            computeMarginalProbabilities(cluster, likelihoods, hypotheses, n_tracks, n_meas);
        }

        return hypotheses;
    }

    // Exact enumeration for small clusters
    void enumerateHypothesesExact(const JPDACluster& cluster,
                                   const std::vector<std::vector<double>>& likelihoods,
                                   std::vector<AssociationHypothesis>& hypotheses,
                                   int n_tracks, int n_meas) {
        // Each track can associate to one measurement or missed detection
        // Each measurement can associate to at most one track
        // Use recursive backtracking

        std::vector<int> assignment(n_tracks, -2);  // -2 = unassigned, -1 = missed, >=0 = meas_idx
        std::vector<bool> meas_used(n_meas, false);

        std::function<void(int, double)> backtrack = [&](int ti, double prob) {
            if (ti == n_tracks) {
                // Valid complete hypothesis
                if (prob > cfg_.hypothesis_prob_threshold) {
                    // Create hypothesis entries
                    for (int t = 0; t < n_tracks; ++t) {
                        AssociationHypothesis h;
                        h.track_id = cluster.track_indices[t];
                        h.meas_id = (assignment[t] >= 0) ? cluster.meas_indices[assignment[t]] : -1;
                        h.likelihood = likelihoods[t][assignment[t] >= 0 ? assignment[t] : n_meas];
                        h.probability = prob;
                        hypotheses.push_back(h);
                    }
                }
                return;
            }

            // Try missed detection
            assignment[ti] = -1;
            backtrack(ti + 1, prob * likelihoods[ti][n_meas]);

            // Try each available measurement
            for (int mi = 0; mi < n_meas; ++mi) {
                if (!meas_used[mi] && likelihoods[ti][mi] > 0) {
                    meas_used[mi] = true;
                    assignment[ti] = mi;
                    backtrack(ti + 1, prob * likelihoods[ti][mi]);
                    meas_used[mi] = false;
                }
            }
            assignment[ti] = -2;
        };

        backtrack(0, 1.0);

        // Limit hypotheses
        if (hypotheses.size() > static_cast<size_t>(cfg_.max_hypotheses_per_cluster)) {
            std::sort(hypotheses.begin(), hypotheses.end(),
                      [](const auto& a, const auto& b) { return a.probability > b.probability; });
            hypotheses.resize(cfg_.max_hypotheses_per_cluster);
            // Renormalize
            double sum = 0;
            for (auto& h : hypotheses) sum += h.probability;
            for (auto& h : hypotheses) h.probability /= sum;
        }
    }

    // Approximate marginal probabilities for large clusters
    void computeMarginalProbabilities(const JPDACluster& cluster,
                                       const std::vector<std::vector<double>>& likelihoods,
                                       std::vector<AssociationHypothesis>& hypotheses,
                                       int n_tracks, int n_meas) {
        // Compute marginal association probability for each track-measurement pair
        // Using JPDA approximation (sum over all feasible joint events)

        // For each track, compute beta_{ti, mi} = sum_{hypotheses with ti->mi} P(h)
        // Approximate: beta_{ti, mi} proportional to likelihood * (1 - sum other tracks claiming mi)

        std::vector<std::vector<double>> beta(n_tracks, std::vector<double>(n_meas + 1, 0));

        // Simple JPDA approximation: beta_{ti,mi} = Pd * L_{ti,mi} / (lambda_fa + sum_k Pd * L_{tk,mi})
        for (int ti = 0; ti < n_tracks; ++ti) {
            double sum_likelihood = 0;
            for (int mi = 0; mi < n_meas; ++mi) {
                sum_likelihood += likelihoods[ti][mi];
            }
            beta[ti][n_meas] = likelihoods[ti][n_meas];  // Missed detection

            for (int mi = 0; mi < n_meas; ++mi) {
                // Competing tracks for this measurement
                double denom = cfg_.lambda_fa;
                for (int tk = 0; tk < n_tracks; ++tk) {
                    denom += cfg_.Pd * likelihoods[tk][mi];
                }
                beta[ti][mi] = (denom > 0) ? cfg_.Pd * likelihoods[ti][mi] / denom : 0;
            }

            // Normalize for this track
            double sum_beta = 0;
            for (int mi = 0; mi <= n_meas; ++mi) sum_beta += beta[ti][mi];
            if (sum_beta > 0) {
                for (int mi = 0; mi <= n_meas; ++mi) beta[ti][mi] /= sum_beta;
            }
        }

        // Create hypothesis entries from marginals
        for (int ti = 0; ti < n_tracks; ++ti) {
            for (int mi = 0; mi < n_meas; ++mi) {
                if (beta[ti][mi] > cfg_.hypothesis_prob_threshold) {
                    AssociationHypothesis h;
                    h.track_id = cluster.track_indices[ti];
                    h.meas_id = cluster.meas_indices[mi];
                    h.likelihood = likelihoods[ti][mi];
                    h.probability = beta[ti][mi];
                    hypotheses.push_back(h);
                }
            }
            // Missed detection
            if (beta[ti][n_meas] > cfg_.hypothesis_prob_threshold) {
                AssociationHypothesis h;
                h.track_id = cluster.track_indices[ti];
                h.meas_id = -1;
                h.likelihood = likelihoods[ti][n_meas];
                h.probability = beta[ti][n_meas];
                hypotheses.push_back(h);
            }
        }
    }

    // Update tracks with combined state estimates from cluster hypotheses
    void updateTracksFromClusters(const std::vector<JPDACluster>& clusters,
                                   const std::vector<MeasurementData>& measurements) {
        // For each track, accumulate weighted state updates
        std::vector<State> state_updates(tracks_.size());
        std::vector<Covariance> cov_updates(tracks_.size());
        std::vector<double> total_weight(tracks_.size(), 0);
        std::vector<bool> has_update(tracks_.size(), false);

        for (const auto& cluster : clusters) {
            for (const auto& h : cluster.hypotheses) {
                if (h.track_id < 0 || h.track_id >= static_cast<int>(tracks_.size())) continue;
                if (!tracks_[h.track_id].initialized) continue;

                JPDATrack& track = tracks_[h.track_id];
                double w = h.probability;

                if (h.meas_id >= 0 && h.meas_id < static_cast<int>(measurements.size())) {
                    // Measurement update with weight w
                    Measurement z = measurements[h.meas_id].z;

                    // Standard EKF update but with weighted innovation
                    Eigen::Matrix<double, 3, 6> H = jacobianH(track.ekf.state());
                    Measurement z_pred = track.ekf.predictedMeasurement();
                    MeasCovariance R = MeasurementNoise().R();
                    MeasCovariance S = H * track.ekf.covariance() * H.transpose() + R;

                    Measurement y = z - z_pred;
                    y(0) = std::atan2(std::sin(y(0)), std::cos(y(0)));
                    y(2) = std::max(-M_PI/2, std::min(M_PI/2, y(2)));

                    Eigen::Matrix<double, 6, 3> K = track.ekf.covariance() * H.transpose() * S.inverse();

                    // Weighted update
                    State x_new = track.ekf.state() + w * K * y;
                    Covariance P_new = (Covariance::Identity() - w * K * H) * track.ekf.covariance() * (Covariance::Identity() - w * K * H).transpose() + w * w * K * R * K.transpose();

                    // Accumulate
                    if (!has_update[h.track_id]) {
                        state_updates[h.track_id] = x_new;
                        cov_updates[h.track_id] = P_new;
                        has_update[h.track_id] = true;
                    } else {
                        state_updates[h.track_id] += w * x_new;
                        cov_updates[h.track_id] += w * P_new;
                    }
                    total_weight[h.track_id] += w;
                } else {
                    // Missed detection - just propagate prediction with weight
                    if (!has_update[h.track_id]) {
                        state_updates[h.track_id] = track.ekf.state();
                        cov_updates[h.track_id] = track.ekf.covariance();
                        has_update[h.track_id] = true;
                    } else {
                        state_updates[h.track_id] += w * track.ekf.state();
                        cov_updates[h.track_id] += w * track.ekf.covariance();
                    }
                    total_weight[h.track_id] += w;
                }
            }
        }

        // Apply combined updates
        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            if (!tracks_[ti].initialized || total_weight[ti] == 0) continue;

            JPDATrack& track = tracks_[ti];
            // Normalize
            track.ekf.state() = state_updates[ti] / total_weight[ti];
            track.ekf.covariance() = cov_updates[ti] / total_weight[ti];

            // Reset coast if any measurement associated
            bool had_meas = false;
            for (const auto& cluster : clusters) {
                for (const auto& h : cluster.hypotheses) {
                    if (h.track_id == static_cast<int>(ti) && h.meas_id >= 0) {
                        had_meas = true;
                        break;
                    }
                }
            }
            if (had_meas) {
                track.coast_cycles = 0;
                track.hit_count++;
                track.last_update_time = measurements.empty() ? 0 : measurements[0].timestamp;
            }
        }
    }

    // Initiate new tracks from unassociated measurements
    void initiateNewTracks(const std::vector<MeasurementData>& measurements,
                           double timestamp,
                           const std::vector<std::vector<int>>& meas_to_track) {
        for (size_t mi = 0; mi < measurements.size(); ++mi) {
            if (meas_to_track[mi].empty() && static_cast<int>(tracks_.size()) < cfg_.max_tracks) {
                // Check if measurement is not too close to existing track
                bool too_close = false;
                for (const auto& track : tracks_) {
                    if (!track.initialized) continue;
                    double dist = (track.predicted_position() - polarToCartesian(measurements[mi].z)).norm();
                    if (dist < 100.0) {  // 100m threshold
                        too_close = true;
                        break;
                    }
                }
                if (!too_close) {
                    JPDATrack new_track;
                    new_track.id = next_track_id_++;
                    new_track.ekf.init(measurements[mi].z, timestamp);
                    new_track.initialized = true;
                    new_track.coast_cycles = 0;
                    new_track.hit_count = 1;
                    new_track.last_update_time = timestamp;
                    tracks_.push_back(std::move(new_track));
                }
            }
        }
    }

    // Track management: delete lost, confirm tentative
    void manageTracks() {
        std::vector<JPDATrack> surviving;
        surviving.reserve(tracks_.size());

        for (auto& track : tracks_) {
            if (!track.initialized) continue;

            if (track.coast_cycles >= cfg_.max_coast_cycles) {
                // Delete track
                continue;
            }

            surviving.push_back(std::move(track));
        }

        tracks_ = std::move(surviving);
    }

    JPDAConfig cfg_;
    std::vector<JPDATrack> tracks_;
    int next_track_id_ = 0;
};

}  // namespace radar_ekf

#endif  // RADAR_EKF_JPDA_HPP