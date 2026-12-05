#ifndef RADAR_EKF_MHT_HPP
#define RADAR_EKF_MHT_HPP

#include <radar_ekf/radar_ekf.hpp>
#include <radar_ekf/jpda.hpp>
#include <radar_ekf/gating.hpp>
#include <Eigen/Dense>
#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <memory>
#include <unordered_map>
#include <deque>
#include <numeric>

namespace radar_ekf {

// ============================================================================
// MHT (Multiple Hypothesis Tracking) - Hypothesis-Oriented
// ============================================================================

/// Key for tracking hypothesis in conflict graph
struct TrackHypKey {
    int track_idx;
    int hyp_id;
    bool operator==(const TrackHypKey& other) const {
        return track_idx == other.track_idx && hyp_id == other.hyp_id;
    }
};

struct TrackHypKeyHash {
    size_t operator()(const TrackHypKey& k) const noexcept {
        return static_cast<size_t>(k.track_idx) * 1000000 + static_cast<size_t>(k.hyp_id);
    }
};

// ============================================================================
// MHT (Multiple Hypothesis Tracking) - Hypothesis-Oriented
// ============================================================================

/// Single hypothesis node in the hypothesis tree
struct MHTHypothesis {
    int id = -1;
    int parent_id = -1;           // Parent hypothesis
    int track_id = -1;            // Track this hypothesis belongs to
    int meas_id = -1;             // Associated measurement (-1 = missed detection)
    int depth = 0;                // Depth in hypothesis tree (time steps)

    // State at this hypothesis
    State x;                      // State estimate
    Covariance P;                 // Covariance

    // Probability
    double log_likelihood = 0;    // Log-likelihood of this hypothesis
    double probability = 0;       // Normalized probability

    // Children
    std::vector<int> children;    // Child hypothesis IDs

    // Metadata
    double timestamp = 0;
    bool is_leaf = true;
    bool pruned = false;

    MHTHypothesis() = default;
    MHTHypothesis(int id_, int parent_, int track_, int meas_, int depth_,
                  const State& x_, const Covariance& P_, double log_like_, double ts_)
        : id(id_), parent_id(parent_), track_id(track_), meas_id(meas_), depth(depth_),
          x(x_), P(P_), log_likelihood(log_like_), timestamp(ts_) {}
};

/// Track hypothesis tree
struct MHTTrack {
    int id = -1;
    std::vector<MHTHypothesis> hypotheses;  // All hypotheses for this track
    std::vector<int> leaf_ids;              // Current leaf hypotheses

    // Best current state (from highest prob leaf)
    State best_state = State::Zero();
    Covariance best_cov = Covariance::Zero();
    double best_prob = 0;

    int hit_count = 0;
    int coast_cycles = 0;
    bool confirmed = false;
    bool deleted = false;

    double last_update_time = 0;
};

/// Global hypothesis (combination of track hypotheses)
struct MHTGlobalHypothesis {
    int id = -1;
    std::vector<int> track_hypothesis_ids;  // One leaf hypothesis per track
    double log_likelihood = 0;
    double probability = 0;
    bool valid = true;
};

/// MHT Configuration
struct MHTConfig {
    // Hypothesis management
    int max_hypotheses_per_track = 100;    // Max hypotheses per track
    int max_global_hypotheses = 500;       // Max global hypotheses
    int max_depth = 50;                    // Max tree depth (time steps)

    // Pruning
    double hypothesis_prob_threshold = 1e-8;  // Prune below this
    double n_scan_pruning = 3;                // N-scan pruning depth
    double merge_threshold = 0.99;            // Merge similar hypotheses

    // Track management
    double Pd = 0.9;                          // Detection probability
    double Pg = 0.99;                         // Gate probability
    double lambda_fa = 1e-6;                  // False alarm density
    int min_hits_for_confirm = 3;
    int max_coast_cycles = 5;
    int max_tracks = 500;

    // Gating - use modular Gate interface
    std::shared_ptr<Gate> gate = std::make_shared<EllipticalGate>(0.999);

    // Scoring
    double track_score_penalty = 0.0;  // Per-step penalty for track existence

    static MHTConfig defaults() { return MHTConfig{}; }
};

/// MHT Tracker
class MHTTracker {
public:
    explicit MHTTracker(const MHTConfig& cfg = MHTConfig::defaults())
        : cfg_(cfg), next_track_id_(0), next_hypothesis_id_(0), next_global_id_(0) {}

    /// Process measurements at timestamp
    void process(const std::vector<MeasurementData>& measurements, double timestamp) {
        if (measurements.empty()) {
            // Only predict - no new hypotheses
            predictAll(timestamp);
            pruneAndNormalize();
            manageTracks();
            return;
        }

        // 1. Predict all track hypotheses to current time
        predictAll(timestamp);

        // 2. For each track, generate child hypotheses from measurements
        generateHypotheses(measurements, timestamp);

        // 3. Form global hypotheses (compatible combinations)
        formGlobalHypotheses(measurements);

        // 4. Prune and normalize probabilities
        pruneAndNormalize();

        // 5. N-scan pruning
        nScanPruning();

        // 6. Merge similar hypotheses
        mergeSimilarHypotheses();

        // 7. Initiate new tracks from unassigned measurements
        initiateNewTracks(measurements, timestamp);

        // 8. Track management
        manageTracks();

        // 9. Update best state estimates
        updateBestEstimates();
    }

    /// Get confirmed tracks
    [[nodiscard]] std::vector<MHTTrack> confirmedTracks() const {
        std::vector<MHTTrack> result;
        for (const auto& t : tracks_) {
            if (t.confirmed && !t.deleted) result.push_back(t);
        }
        return result;
    }

    /// Get all tracks
    [[nodiscard]] const std::vector<MHTTrack>& allTracks() const { return tracks_; }

    /// Get track by ID
    [[nodiscard]] const MHTTrack* getTrack(int id) const {
        for (const auto& t : tracks_) if (t.id == id) return &t;
        return nullptr;
    }

    /// Get global hypotheses
    [[nodiscard]] const std::vector<MHTGlobalHypothesis>& globalHypotheses() const {
        return global_hypotheses_;
    }

private:
    // Predict all track hypotheses
    void predictAll(double timestamp) {
        for (auto& track : tracks_) {
            if (track.deleted) continue;

            for (auto& hyp : track.hypotheses) {
                if (hyp.pruned) continue;

                double dt = timestamp - hyp.timestamp;
                if (dt <= 0) continue;

                // Predict state
                Eigen::Matrix<double, 6, 6> F = transitionMatrix(dt);
                hyp.x = F * hyp.x;
                ProcessNoise pn;
                pn.q = 0.5;
                hyp.P = F * hyp.P * F.transpose() + pn.Q(dt);

                hyp.timestamp = timestamp;
            }
            track.coast_cycles++;
        }
    }

    // Generate measurement hypotheses for each track
    void generateHypotheses(const std::vector<MeasurementData>& measurements, double timestamp) {
        for (auto& track : tracks_) {
            if (track.deleted) continue;

            std::vector<int> new_hyp_ids;
            new_hyp_ids.reserve(track.leaf_ids.size() * (measurements.size() + 1));

            for (int leaf_id : track.leaf_ids) {
                if (leaf_id < 0 || leaf_id >= static_cast<int>(track.hypotheses.size())) continue;
                MHTHypothesis& parent = track.hypotheses[leaf_id];
                if (parent.pruned) continue;

                // Missed detection hypothesis
                MHTHypothesis miss_hyp(
                    next_hypothesis_id_++, parent.id, track.id, -1, parent.depth + 1,
                    parent.x, parent.P,
                    parent.log_likelihood + std::log(1.0 - cfg_.Pd),
                    timestamp
                );
                track.hypotheses.push_back(miss_hyp);
                new_hyp_ids.push_back(miss_hyp.id);
                parent.children.push_back(miss_hyp.id);
                parent.is_leaf = false;

                // Measurement hypotheses
                Measurement z_pred = h(parent.x);
                Eigen::Matrix<double, 3, 6> H = jacobianH(parent.x);
                MeasCovariance R = MeasurementNoise().R();
                MeasCovariance S = H * parent.P * H.transpose() + R;

                for (size_t mi = 0; mi < measurements.size(); ++mi) {
                    const Measurement& z = measurements[mi].z;
                    Measurement y = z - z_pred;
                    y(0) = std::atan2(std::sin(y(0)), std::cos(y(0)));
                    y(2) = std::max(-M_PI/2, std::min(M_PI/2, y(2)));
                    
                    // Use modular gate interface
                    GateResult gate_result = cfg_.gate->check(z, z_pred, S);
                    if (!gate_result.in_gate) continue;  // Outside gate
                    
                    double d2 = gate_result.distance;
                    double det_S = S.determinant();
                    if (det_S <= 0) continue;

                    double log_lik = -0.5 * d2 - 0.5 * 3 * std::log(2*M_PI) - 0.5 * std::log(det_S);

                    // EKF update
                    Eigen::Matrix<double, 6, 3> K = parent.P * H.transpose() * S.inverse();
                    State x_upd = parent.x + K * y;
                    Covariance P_upd = (Covariance::Identity() - K * H) * parent.P;

                    MHTHypothesis meas_hyp(
                        next_hypothesis_id_++, parent.id, track.id, static_cast<int>(mi),
                        parent.depth + 1, x_upd, P_upd,
                        parent.log_likelihood + log_lik + std::log(cfg_.Pd),
                        timestamp
                    );
                    track.hypotheses.push_back(meas_hyp);
                    new_hyp_ids.push_back(meas_hyp.id);
                    parent.children.push_back(meas_hyp.id);
                }
            }

            track.leaf_ids = new_hyp_ids;

            // Prune track hypotheses if too many
            if (static_cast<int>(track.leaf_ids.size()) > cfg_.max_hypotheses_per_track) {
                pruneTrackHypotheses(track);
            }
        }
    }

    // Prune track hypotheses to max limit
    void pruneTrackHypotheses(MHTTrack& track) {
        // Sort leaves by probability (descending)
        std::vector<std::pair<int, double>> leaf_probs;
        for (int leaf_id : track.leaf_ids) {
            if (leaf_id >= 0 && leaf_id < static_cast<int>(track.hypotheses.size()) &&
                !track.hypotheses[leaf_id].pruned) {
                leaf_probs.emplace_back(leaf_id, track.hypotheses[leaf_id].log_likelihood);
            }
        }

        std::sort(leaf_probs.begin(), leaf_probs.end(),
                  [](const auto& a, const auto& b) { return a.second > b.second; });

        // Keep top N
        std::vector<int> new_leaves;
        for (size_t i = 0; i < std::min<size_t>(leaf_probs.size(), cfg_.max_hypotheses_per_track); ++i) {
            new_leaves.push_back(leaf_probs[i].first);
        }

        // Mark others as pruned
        for (size_t i = cfg_.max_hypotheses_per_track; i < leaf_probs.size(); ++i) {
            track.hypotheses[leaf_probs[i].first].pruned = true;
        }

        track.leaf_ids = new_leaves;
    }

    // Form global hypotheses (compatible combinations across tracks)
    void formGlobalHypotheses(const std::vector<MeasurementData>& measurements) {
        // Build conflict graph: which track hypotheses share measurements
        std::unordered_map<int, std::vector<TrackHypKey>> meas_to_track_hyps;  // meas_id -> list of (track_idx, hyp_id)

        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            if (tracks_[ti].deleted) continue;
            for (int leaf_id : tracks_[ti].leaf_ids) {
                if (leaf_id < 0 || leaf_id >= static_cast<int>(tracks_[ti].hypotheses.size())) continue;
                const auto& hyp = tracks_[ti].hypotheses[leaf_id];
                if (hyp.pruned || hyp.meas_id < 0) continue;
                meas_to_track_hyps[hyp.meas_id].push_back({static_cast<int>(ti), leaf_id});
            }
        }

        // Find conflicting sets
        std::vector<std::vector<TrackHypKey>> conflict_sets;
        for (auto& [meas_id, hyps] : meas_to_track_hyps) {
            if (hyps.size() > 1) {
                conflict_sets.push_back(hyps);
            }
        }

        // Generate compatible global hypotheses using branch and bound
        if (conflict_sets.empty()) {
            // No conflicts - single global hypothesis
            MHTGlobalHypothesis gh;
            gh.id = next_global_id_++;
            double total_ll = 0;
            for (size_t ti = 0; ti < tracks_.size(); ++ti) {
                if (tracks_[ti].deleted) continue;
                // Pick highest prob leaf
                int best_leaf = -1;
                double best_ll = -std::numeric_limits<double>::infinity();
                for (int leaf_id : tracks_[ti].leaf_ids) {
                    if (leaf_id >= 0 && leaf_id < static_cast<int>(tracks_[ti].hypotheses.size()) &&
                        !tracks_[ti].hypotheses[leaf_id].pruned &&
                        tracks_[ti].hypotheses[leaf_id].log_likelihood > best_ll) {
                        best_ll = tracks_[ti].hypotheses[leaf_id].log_likelihood;
                        best_leaf = leaf_id;
                    }
                }
                if (best_leaf >= 0) {
                    gh.track_hypothesis_ids.push_back(best_leaf);
                    total_ll += best_ll;
                }
            }
            gh.log_likelihood = total_ll;
            global_hypotheses_ = {gh};
        } else {
            // Use Murty's algorithm or top-K assignment
            generateGlobalHypothesesMurty(conflict_sets);
        }
    }

    // Generate global hypotheses using Murty's algorithm (top-K assignment)
    void generateGlobalHypothesesMurty(const std::vector<std::vector<TrackHypKey>>& conflict_sets) {
        // Build assignment problem
        // Tracks x Measurements, cost = -log_likelihood

        std::vector<int> active_tracks;
        for (size_t ti = 0; ti < tracks_.size(); ++ti) {
            if (!tracks_[ti].deleted && !tracks_[ti].leaf_ids.empty()) {
                active_tracks.push_back(static_cast<int>(ti));
            }
        }

        if (active_tracks.empty()) {
            global_hypotheses_.clear();
            return;
        }

        // For each track, create options: missed detection + each measurement hypothesis
        struct TrackOption {
            int track_idx;
            int hyp_id;
            int meas_id;  // -1 for missed
            double log_likelihood;
        };

        std::vector<std::vector<TrackOption>> track_options(active_tracks.size());

        for (size_t i = 0; i < active_tracks.size(); ++i) {
            int ti = active_tracks[i];
            for (int leaf_id : tracks_[ti].leaf_ids) {
                if (leaf_id < 0 || leaf_id >= static_cast<int>(tracks_[ti].hypotheses.size())) continue;
                const auto& hyp = tracks_[ti].hypotheses[leaf_id];
                if (hyp.pruned) continue;

                track_options[i].push_back({ti, leaf_id, hyp.meas_id, hyp.log_likelihood});
            }
        }

        // Helper to compute max measurement ID
        auto get_max_meas_id = [&](const std::vector<std::vector<TrackOption>>& opts) -> int {
            int max_meas = -1;
            for (const auto& track_opts : opts) {
                for (const auto& o : track_opts) {
                    max_meas = std::max(max_meas, o.meas_id);
                }
            }
            return max_meas;
        };

        // Generate top-K global hypotheses using recursive search with pruning
        std::vector<MHTGlobalHypothesis> global_hyps;
        std::vector<int> current_assignment(active_tracks.size(), -1);
        int max_meas_id = get_max_meas_id(track_options);
        std::vector<bool> meas_used(std::max(0, max_meas_id + 1), false);

        double best_possible = 0;
        for (const auto& opts : track_options) {
            double max_ll = -std::numeric_limits<double>::infinity();
            for (const auto& o : opts) max_ll = std::max(max_ll, o.log_likelihood);
            best_possible += max_ll;
        }

        std::function<void(int, double)> search = [&](int track_idx, double current_ll) {
            if (static_cast<int>(global_hyps.size()) >= cfg_.max_global_hypotheses) return;
            if (track_idx == static_cast<int>(active_tracks.size())) {
                // Complete assignment
                MHTGlobalHypothesis gh;
                gh.id = next_global_id_++;
                gh.track_hypothesis_ids = current_assignment;
                gh.log_likelihood = current_ll;
                global_hyps.push_back(gh);
                return;
            }

            // Bound: if even with best remaining we can't beat worst in queue, prune
            double remaining_best = 0;
            for (int i = track_idx; i < static_cast<int>(track_options.size()); ++i) {
                double max_ll = -std::numeric_limits<double>::infinity();
                for (const auto& o : track_options[i]) max_ll = std::max(max_ll, o.log_likelihood);
                remaining_best += max_ll;
            }
            if (!global_hyps.empty() && current_ll + remaining_best < global_hyps.back().log_likelihood) {
                return;
            }

            for (const auto& opt : track_options[track_idx]) {
                if (opt.meas_id >= 0 && meas_used[opt.meas_id]) continue;

                current_assignment[track_idx] = opt.hyp_id;
                if (opt.meas_id >= 0) meas_used[opt.meas_id] = true;

                search(track_idx + 1, current_ll + opt.log_likelihood);

                if (opt.meas_id >= 0) meas_used[opt.meas_id] = false;
            }
        };

        // Sort tracks by number of options (fewest first) for better pruning
        std::vector<int> track_order(active_tracks.size());
        std::iota(track_order.begin(), track_order.end(), 0);
        std::sort(track_order.begin(), track_order.end(),
                  [&](int a, int b) { return track_options[a].size() < track_options[b].size(); });

        // Reorder track_options
        std::vector<std::vector<TrackOption>> reordered_options;
        reordered_options.reserve(track_options.size());
        for (int idx : track_order) reordered_options.push_back(track_options[idx]);
        track_options = std::move(reordered_options);

        // We need to map back the hyp_ids to original track indices
        // Simplified: just search with original order for now
        search(0, 0.0);

        // Sort by likelihood descending
        std::sort(global_hyps.begin(), global_hyps.end(),
                  [](const auto& a, const auto& b) { return a.log_likelihood > b.log_likelihood; });

        // Keep top K
        if (static_cast<int>(global_hyps.size()) > cfg_.max_global_hypotheses) {
            global_hyps.resize(cfg_.max_global_hypotheses);
        }

        global_hypotheses_ = std::move(global_hyps);
    }

    // Prune and normalize global hypothesis probabilities
    void pruneAndNormalize() {
        if (global_hypotheses_.empty()) return;

        // Convert log-likelihoods to probabilities
        double max_ll = global_hypotheses_[0].log_likelihood;
        double sum_exp = 0;
        for (auto& gh : global_hypotheses_) {
            if (gh.log_likelihood < max_ll - 50) {  // Too small, prune
                gh.valid = false;
                continue;
            }
            gh.probability = std::exp(gh.log_likelihood - max_ll);
            sum_exp += gh.probability;
        }

        // Normalize
        for (auto& gh : global_hypotheses_) {
            if (gh.valid) gh.probability /= sum_exp;
        }

        // Remove invalid
        global_hypotheses_.erase(
            std::remove_if(global_hypotheses_.begin(), global_hypotheses_.end(),
                          [](const auto& gh) { return !gh.valid; }),
            global_hypotheses_.end());

        // Update individual hypothesis probabilities from global hypotheses
        for (auto& track : tracks_) {
            for (auto& hyp : track.hypotheses) {
                hyp.probability = 0;
            }
        }

        for (const auto& gh : global_hypotheses_) {
            for (int hyp_id : gh.track_hypothesis_ids) {
                // Find which track this hyp belongs to
                for (auto& track : tracks_) {
                    if (hyp_id >= 0 && hyp_id < static_cast<int>(track.hypotheses.size())) {
                        track.hypotheses[hyp_id].probability += gh.probability;
                        break;
                    }
                }
            }
        }

        // Prune low-probability track hypotheses
        for (auto& track : tracks_) {
            std::vector<int> new_leaves;
            for (int leaf_id : track.leaf_ids) {
                if (leaf_id >= 0 && leaf_id < static_cast<int>(track.hypotheses.size()) &&
                    track.hypotheses[leaf_id].probability >= cfg_.hypothesis_prob_threshold) {
                    new_leaves.push_back(leaf_id);
                } else if (leaf_id >= 0 && leaf_id < static_cast<int>(track.hypotheses.size())) {
                    track.hypotheses[leaf_id].pruned = true;
                }
            }
            track.leaf_ids = new_leaves;
        }
    }

    // N-scan pruning: collapse tree at depth N
    void nScanPruning() {
        int n_scan = static_cast<int>(cfg_.n_scan_pruning);
        for (auto& track : tracks_) {
            if (track.deleted) continue;

            // Find hypotheses at depth (max_depth - n_scan)
            int max_depth = 0;
            for (const auto& hyp : track.hypotheses) {
                if (!hyp.pruned) max_depth = std::max(max_depth, hyp.depth);
            }

            int prune_depth = max_depth - n_scan;
            if (prune_depth < 0) continue;

            // At prune_depth, keep only the best hypothesis per track, collapse others
            std::unordered_map<int, int> best_at_depth;  // track -> best hyp_id
            for (const auto& hyp : track.hypotheses) {
                if (hyp.pruned || hyp.depth != prune_depth) continue;
                if (!best_at_depth.count(track.id) ||
                    hyp.log_likelihood > track.hypotheses[best_at_depth[track.id]].log_likelihood) {
                    best_at_depth[track.id] = hyp.id;
                }
            }

            // Mark all other hypotheses at prune_depth and their descendants as pruned
            for (auto& hyp : track.hypotheses) {
                if (hyp.pruned || hyp.depth != prune_depth) continue;
                if (best_at_depth[track.id] != hyp.id) {
                    pruneSubtree(track, hyp.id);
                }
            }
        }
    }

    // Prune a hypothesis and all its descendants
    void pruneSubtree(MHTTrack& track, int hyp_id) {
        std::queue<int> q;
        q.push(hyp_id);
        while (!q.empty()) {
            int id = q.front(); q.pop();
            if (id < 0 || id >= static_cast<int>(track.hypotheses.size())) continue;
            auto& hyp = track.hypotheses[id];
            if (hyp.pruned) continue;
            hyp.pruned = true;
            for (int child_id : hyp.children) q.push(child_id);
        }
    }

    // Merge similar hypotheses (same measurement history, similar states)
    void mergeSimilarHypotheses() {
        for (auto& track : tracks_) {
            if (track.deleted) continue;

            // Group leaves by measurement sequence signature
            std::unordered_map<std::string, std::vector<int>> groups;

            for (int leaf_id : track.leaf_ids) {
                if (leaf_id < 0 || leaf_id >= static_cast<int>(track.hypotheses.size())) continue;
                const auto& hyp = track.hypotheses[leaf_id];
                if (hyp.pruned) continue;

                // Build signature from measurement associations
                std::string sig;
                const MHTHypothesis* curr = &hyp;
                int steps = 0;
                while (curr && steps < 5) {  // Last 5 steps
                    sig += (curr->meas_id >= 0 ? "m" + std::to_string(curr->meas_id) : "0");
                    sig += "|";
                    if (curr->parent_id < 0) break;
                    // Find parent
                    bool found = false;
                    for (const auto& h : track.hypotheses) {
                        if (h.id == curr->parent_id) {
                            curr = &h;
                            found = true;
                            break;
                        }
                    }
                    if (!found) break;
                    steps++;
                }
                groups[sig].push_back(leaf_id);
            }

            // Merge within each group
            for (auto& [sig, ids] : groups) {
                if (ids.size() <= 1) continue;

                // Merge all but the best
                int best_id = ids[0];
                double best_ll = track.hypotheses[best_id].log_likelihood;
                for (int id : ids) {
                    if (track.hypotheses[id].log_likelihood > best_ll) {
                        best_ll = track.hypotheses[id].log_likelihood;
                        best_id = id;
                    }
                }

                // Merge others into best
                for (int id : ids) {
                    if (id == best_id) continue;
                    if (track.hypotheses[id].probability / track.hypotheses[best_id].probability > cfg_.merge_threshold) {
                        // Similar enough - merge
                        mergeHypotheses(track, best_id, id);
                    }
                }
            }
        }
    }

    // Merge hyp_src into hyp_dst
    void mergeHypotheses(MHTTrack& track, int dst_id, int src_id) {
        if (dst_id == src_id) return;
        if (dst_id < 0 || dst_id >= static_cast<int>(track.hypotheses.size())) return;
        if (src_id < 0 || src_id >= static_cast<int>(track.hypotheses.size())) return;

        auto& dst = track.hypotheses[dst_id];
        auto& src = track.hypotheses[src_id];

        if (src.pruned) return;

        // Probability-weighted merge of state and covariance
        double w_dst = dst.probability;
        double w_src = src.probability;
        double w_sum = w_dst + w_src;

        if (w_sum > 0) {
            dst.x = (w_dst * dst.x + w_src * src.x) / w_sum;
            // Covariance merge (approximate)
            dst.P = (w_dst * dst.P + w_src * src.P) / w_sum;
            dst.probability = w_sum;
            dst.log_likelihood = std::log(w_sum) + std::max(dst.log_likelihood, src.log_likelihood);
        }

        // Transfer children
        for (int child_id : src.children) {
            if (child_id >= 0 && child_id < static_cast<int>(track.hypotheses.size())) {
                track.hypotheses[child_id].parent_id = dst_id;
                dst.children.push_back(child_id);
            }
        }

        src.pruned = true;

        // Update leaf_ids
        auto it = std::find(track.leaf_ids.begin(), track.leaf_ids.end(), src_id);
        if (it != track.leaf_ids.end()) {
            track.leaf_ids.erase(it);
        }
    }

    // Initiate new tracks from unassigned measurements
    void initiateNewTracks(const std::vector<MeasurementData>& measurements, double timestamp) {
        // Find measurements not used in any global hypothesis
        std::vector<bool> meas_used(measurements.size(), false);

        for (const auto& gh : global_hypotheses_) {
            for (int hyp_id : gh.track_hypothesis_ids) {
                for (const auto& track : tracks_) {
                    if (hyp_id >= 0 && hyp_id < static_cast<int>(track.hypotheses.size())) {
                        const auto& hyp = track.hypotheses[hyp_id];
                        if (hyp.meas_id >= 0 && hyp.meas_id < static_cast<int>(measurements.size())) {
                            meas_used[hyp.meas_id] = true;
                        }
                    }
                }
            }
        }

        for (size_t mi = 0; mi < measurements.size(); ++mi) {
            if (!meas_used[mi] && static_cast<int>(tracks_.size()) < cfg_.max_tracks) {
                // Check if close to existing track
                Eigen::Vector3d pos = polarToCartesian(measurements[mi].z);
                bool too_close = false;
                for (const auto& track : tracks_) {
                    if (track.deleted) continue;
                    double dist = (track.best_state.head<3>() - pos).norm();
                    if (dist < 100.0) { too_close = true; break; }
                }
                if (!too_close) {
                    MHTTrack new_track;
                    new_track.id = next_track_id_++;
                    new_track.confirmed = false;
                    new_track.hit_count = 1;
                    new_track.coast_cycles = 0;
                    new_track.last_update_time = timestamp;

                    // Initial hypothesis
                    State x_init;
                    x_init << pos(0), pos(1), pos(2), 0, 0, 0;
                    Covariance P_init = Covariance::Zero();
                    P_init.diagonal() << 1e6, 1e6, 1e6, 1e4, 1e4, 1e4;

                    MHTHypothesis init_hyp(
                        next_hypothesis_id_++, -1, new_track.id, static_cast<int>(mi),
                        0, x_init, P_init, std::log(cfg_.Pd), timestamp
                    );
                    new_track.hypotheses.push_back(init_hyp);
                    new_track.leaf_ids = {init_hyp.id};
                    new_track.best_state = x_init;
                    new_track.best_cov = P_init;

                    tracks_.push_back(std::move(new_track));
                }
            }
        }
    }

    // Track management
    void manageTracks() {
        for (auto& track : tracks_) {
            if (track.deleted) continue;

            // Check confirmation
            if (!track.confirmed && track.hit_count >= cfg_.min_hits_for_confirm) {
                track.confirmed = true;
            }

            // Check deletion
            if (track.coast_cycles >= cfg_.max_coast_cycles) {
                track.deleted = true;
            }
        }

        // Remove deleted tracks (keep for history if needed, or actually erase)
        tracks_.erase(
            std::remove_if(tracks_.begin(), tracks_.end(),
                          [](const auto& t) { return t.deleted; }),
            tracks_.end());
    }

    // Update best estimates from highest probability leaf
    void updateBestEstimates() {
        for (auto& track : tracks_) {
            if (track.deleted || track.leaf_ids.empty()) continue;

            int best_leaf = -1;
            double best_prob = -1;
            for (int leaf_id : track.leaf_ids) {
                if (leaf_id >= 0 && leaf_id < static_cast<int>(track.hypotheses.size()) &&
                    !track.hypotheses[leaf_id].pruned &&
                    track.hypotheses[leaf_id].probability > best_prob) {
                    best_prob = track.hypotheses[leaf_id].probability;
                    best_leaf = leaf_id;
                }
            }

            if (best_leaf >= 0) {
                const auto& hyp = track.hypotheses[best_leaf];
                track.best_state = hyp.x;
                track.best_cov = hyp.P;
                track.best_prob = best_prob;
            }
        }
    }

    MHTConfig cfg_;
    std::vector<MHTTrack> tracks_;
    std::vector<MHTGlobalHypothesis> global_hypotheses_;
    int next_track_id_ = 0;
    int next_hypothesis_id_ = 0;
    int next_global_id_ = 0;
};

}  // namespace radar_ekf

#endif  // RADAR_EKF_MHT_HPP