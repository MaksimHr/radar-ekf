#ifndef RADAR_EKF_GATING_HPP
#define RADAR_EKF_GATING_HPP

#include <radar_ekf/radar_ekf.hpp>
#include <Eigen/Dense>
#include <cmath>
#include <limits>

namespace radar_ekf {

// ============================================================================
// Gating Interface - Abstract Base Class
// ============================================================================

struct GateResult {
    bool in_gate = false;
    double distance = 0.0;
    double threshold = 0.0;
};

class Gate {
public:
    virtual ~Gate() = default;
    
    /// Check if measurement is within gate
    virtual GateResult check(const Measurement& z, 
                             const Measurement& z_pred, 
                             const MeasCovariance& S) const = 0;
    
    /// Get gate threshold
    virtual double threshold() const = 0;
    
    /// Set gate threshold
    virtual void setThreshold(double thresh) = 0;
    
    /// Get gate volume (for PDA/JPDA calculations)
    virtual double volume() const = 0;
};

// ============================================================================
// Elliptical Gate (Mahalanobis distance based)
// ============================================================================

class EllipticalGate : public Gate {
public:
    EllipticalGate(double prob = 0.99) {
        setProbability(prob);
    }
    
    void setProbability(double prob) {
        prob_ = prob;
        // Chi-square inverse CDF for 3 DOF (az, range, el)
        static const std::array<std::pair<double, double>, 6> chi2_table = {{
            {0.90, 6.25}, {0.95, 7.81}, {0.975, 9.35}, 
            {0.99, 11.34}, {0.995, 12.84}, {0.999, 16.27}
        }};
        
        // Linear interpolation
        for (size_t i = 0; i < chi2_table.size() - 1; ++i) {
            if (prob >= chi2_table[i].first && prob <= chi2_table[i+1].first) {
                double t = (prob - chi2_table[i].first) / (chi2_table[i+1].first - chi2_table[i].first);
                threshold_ = chi2_table[i].second + t * (chi2_table[i+1].second - chi2_table[i].second);
                return;
            }
        }
        if (prob < 0.90) threshold_ = 6.25;
        else threshold_ = 16.27;
    }
    
    double probability() const { return prob_; }
    void setThreshold(double thresh) override { threshold_ = thresh; }
    double threshold() const override { return threshold_; }
    
    GateResult check(const Measurement& z, 
                     const Measurement& z_pred, 
                     const MeasCovariance& S) const override {
        GateResult result;
        result.threshold = threshold_;
        
        Measurement y = z - z_pred;
        // Normalize azimuth to [-pi, pi]
        y(0) = std::atan2(std::sin(y(0)), std::cos(y(0)));
        // Normalize elevation to [-pi/2, pi/2]
        y(2) = std::max(-M_PI/2, std::min(M_PI/2, y(2)));
        
        double d2 = 0.0;
        if (S.determinant() > 1e-12) {
            d2 = y.transpose() * S.inverse() * y;
        } else {
            d2 = std::numeric_limits<double>::infinity();
        }
        
        result.distance = d2;
        result.in_gate = (d2 <= threshold_);
        return result;
    }
    
    double volume() const override {
        // Volume of ellipsoid: V = (pi^(n/2) / Gamma(n/2+1)) * sqrt(det(S)) * threshold^(n/2)
        // For 3D: V = (4/3) * pi * sqrt(det(S)) * threshold^(3/2)
        // We return normalized volume without S (caller must multiply by sqrt(det(S)))
        return (4.0/3.0) * M_PI * std::pow(threshold_, 1.5);
    }

private:
    double prob_ = 0.99;
    double threshold_ = 11.34;
};

// ============================================================================
// Rectangular Gate (bounds per measurement dimension)
// ============================================================================

class RectangularGate : public Gate {
public:
    RectangularGate(double az_max = M_PI, double rng_max = 5000.0, double el_max = M_PI/2) {
        bounds_ << az_max, rng_max, el_max;
    }
    
    void setBounds(double az_max, double rng_max, double el_max) {
        bounds_ << az_max, rng_max, el_max;
    }
    
    void setThreshold(double thresh) override {
        // Not applicable for rectangular gate
        (void)thresh;
    }
    
    double threshold() const override {
        return bounds_.maxCoeff();
    }
    
    GateResult check(const Measurement& z, 
                     const Measurement& z_pred, 
                     const MeasCovariance& S) const override {
        GateResult result;
        result.threshold = bounds_.maxCoeff();
        
        Measurement y = z - z_pred;
        y(0) = std::atan2(std::sin(y(0)), std::cos(y(0)));
        y(2) = std::max(-M_PI/2, std::min(M_PI/2, y(2)));
        
        double d2 = 0.0;
        for (int i = 0; i < 3; ++i) {
            double normalized = y(i) / bounds_(i);
            d2 += normalized * normalized;
        }
        
        result.distance = d2;
        result.in_gate = (std::abs(y(0)) <= bounds_(0) && 
                          std::abs(y(1)) <= bounds_(1) && 
                          std::abs(y(2)) <= bounds_(2));
        return result;
    }
    
    double volume() const override {
        // Volume of rectangular box
        return 8.0 * bounds_(0) * bounds_(1) * bounds_(2);
    }

private:
    Eigen::Vector3d bounds_;
};

// ============================================================================
// Adaptive Gate (threshold adapts based on track quality)
// ============================================================================

class AdaptiveGate : public Gate {
public:
    AdaptiveGate(double base_prob = 0.99, double min_prob = 0.90, double max_prob = 0.999)
        : base_prob_(base_prob), min_prob_(min_prob), max_prob_(max_prob) {
        elliptical_gate_.setProbability(base_prob);
    }
    
    void updateTrackQuality(double quality) {
        // quality in [0, 1] - 1 = high quality, 0 = low quality
        // Increase gate for low quality tracks, decrease for high quality
        double prob = base_prob_ + (1.0 - quality) * (max_prob_ - base_prob_);
        prob = std::max(min_prob_, std::min(max_prob_, prob));
        elliptical_gate_.setProbability(prob);
    }
    
    void setThreshold(double thresh) override {
        elliptical_gate_.setThreshold(thresh);
    }
    
    double threshold() const override {
        return elliptical_gate_.threshold();
    }
    
    GateResult check(const Measurement& z, 
                     const Measurement& z_pred, 
                     const MeasCovariance& S) const override {
        return elliptical_gate_.check(z, z_pred, S);
    }
    
    double volume() const override {
        return elliptical_gate_.volume();
    }
    
    double probability() const { return elliptical_gate_.probability(); }

private:
    EllipticalGate elliptical_gate_;
    double base_prob_;
    double min_prob_;
    double max_prob_;
};

}  // namespace radar_ekf

#endif  // RADAR_EKF_GATING_HPP