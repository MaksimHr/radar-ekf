#ifndef RADAR_EKF_IMM_HPP
#define RADAR_EKF_IMM_HPP

#include <radar_ekf/radar_ekf.hpp>
#include <Eigen/Dense>
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <memory>
#include <functional>
#include <unordered_map>

namespace radar_ekf {

// ============================================================================
// Motion Models for IMM
// ============================================================================

/// Model type enumeration
enum class MotionModel : uint8_t {
    CV = 0,   // Constant Velocity (6D state)
    CA = 1,   // Constant Acceleration (9D state)
    CT = 2,   // Coordinated Turn (7D state: x,y,z,vx,vy,vz,omega)
    SINGER = 3 // Singer (exponentially correlated acceleration, 9D state)
};

constexpr size_t NUM_MODELS = 4;  // Updated for Singer

/// Base class for motion models
struct MotionModelBase {
    virtual ~MotionModelBase() = default;
    virtual size_t stateDim() const noexcept = 0;
    virtual size_t measDim() const noexcept = 0;
    virtual Eigen::MatrixXd transitionMatrix(double dt) const noexcept = 0;
    virtual Eigen::MatrixXd processNoiseQ(double dt, double q) const noexcept = 0;
    virtual Eigen::VectorXd predictState(const Eigen::VectorXd& x, double dt) const noexcept = 0;
    virtual Eigen::MatrixXd predictCovariance(const Eigen::MatrixXd& P, double dt, double q) const noexcept = 0;
    virtual Eigen::VectorXd measurementFunction(const Eigen::VectorXd& x) const noexcept = 0;
    virtual Eigen::MatrixXd measurementJacobian(const Eigen::VectorXd& x) const noexcept = 0;
    virtual Eigen::VectorXd projectState(const Eigen::VectorXd& x) const noexcept = 0;  // to common 6D
    virtual Eigen::MatrixXd projectCovariance(const Eigen::MatrixXd& P) const noexcept = 0;
    virtual Eigen::VectorXd injectState(const Eigen::VectorXd& x_common) const noexcept = 0;  // from 6D to model
    virtual Eigen::MatrixXd injectCovariance(const Eigen::MatrixXd& P_common) const noexcept = 0;
};

/// Constant Velocity (CV) model - 6D state [x,y,z,vx,vy,vz]
struct CVModel : MotionModelBase {
    size_t stateDim() const noexcept override { return 6; }
    size_t measDim() const noexcept override { return 3; }

    Eigen::MatrixXd transitionMatrix(double dt) const noexcept override {
        Eigen::MatrixXd F = Eigen::MatrixXd::Identity(6, 6);
        F(0, 3) = F(1, 4) = F(2, 5) = dt;
        return F;
    }

    Eigen::MatrixXd processNoiseQ(double dt, double q) const noexcept override {
        Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(6, 6);
        double dt2 = dt * dt;
        double dt3 = dt2 * dt;
        double dt4 = dt3 * dt;
        for (int i = 0; i < 3; ++i) {
            Q(i, i)     = q * dt3 / 3.0;
            Q(i, i + 3) = q * dt2 / 2.0;
            Q(i + 3, i) = q * dt2 / 2.0;
            Q(i + 3, i + 3) = q * dt;
        }
        return Q;
    }

    Eigen::VectorXd predictState(const Eigen::VectorXd& x, double dt) const noexcept override {
        Eigen::MatrixXd F = transitionMatrix(dt);
        return F * x;
    }

    Eigen::MatrixXd predictCovariance(const Eigen::MatrixXd& P, double dt, double q) const noexcept override {
        Eigen::MatrixXd F = transitionMatrix(dt);
        return F * P * F.transpose() + processNoiseQ(dt, q);
    }

    Eigen::VectorXd measurementFunction(const Eigen::VectorXd& x) const noexcept override {
        Eigen::VectorXd z(3);
        double px = x(0), py = x(1), pz = x(2);
        double range = std::sqrt(px*px + py*py + pz*pz);
        if (range > 1e-9) {
            z(0) = std::atan2(py, px);
            z(1) = range;
            z(2) = std::asin(pz / range);
        } else {
            z.setZero();
        }
        return z;
    }

    Eigen::MatrixXd measurementJacobian(const Eigen::VectorXd& x) const noexcept override {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 6);
        double px = x(0), py = x(1), pz = x(2);
        double range2 = px*px + py*py + pz*pz;
        double range = std::sqrt(range2);
        double range3 = range2 * range;
        double xy2 = px*px + py*py;
        double xy = std::sqrt(xy2);

        if (range > 1e-9 && xy > 1e-9) {
            H(0, 0) = -py / xy2;
            H(0, 1) =  px / xy2;
            H(0, 2) =  0.0;

            H(1, 0) = px / range;
            H(1, 1) = py / range;
            H(1, 2) = pz / range;

            H(2, 0) = -px * pz / (range2 * xy);
            H(2, 1) = -py * pz / (range2 * xy);
            H(2, 2) =  xy / range2;
        }
        return H;
    }

    Eigen::VectorXd projectState(const Eigen::VectorXd& x) const noexcept override {
        return x;  // Already 6D
    }

    Eigen::MatrixXd projectCovariance(const Eigen::MatrixXd& P) const noexcept override {
        return P;  // Already 6x6
    }

    Eigen::VectorXd injectState(const Eigen::VectorXd& x_common) const noexcept override {
        return x_common;  // Already 6D
    }

    Eigen::MatrixXd injectCovariance(const Eigen::MatrixXd& P_common) const noexcept override {
        return P_common;  // Already 6x6
    }
};

/// Constant Acceleration (CA) model - 9D state [x,y,z,vx,vy,vz,ax,ay,az]
struct CAModel : MotionModelBase {
    size_t stateDim() const noexcept override { return 9; }
    size_t measDim() const noexcept override { return 3; }

    Eigen::MatrixXd transitionMatrix(double dt) const noexcept override {
        Eigen::MatrixXd F = Eigen::MatrixXd::Identity(9, 9);
        double dt2 = dt * dt;
        for (int i = 0; i < 3; ++i) {
            F(i, i + 3) = dt;
            F(i, i + 6) = dt2 / 2.0;
            F(i + 3, i + 6) = dt;
        }
        return F;
    }

    Eigen::MatrixXd processNoiseQ(double dt, double q) const noexcept override {
        Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(9, 9);
        double dt2 = dt * dt;
        double dt3 = dt2 * dt;
        double dt4 = dt3 * dt;
        double dt5 = dt4 * dt;
        for (int i = 0; i < 3; ++i) {
            Q(i, i)       = q * dt5 / 20.0;
            Q(i, i + 3)   = q * dt4 / 8.0;
            Q(i, i + 6)   = q * dt3 / 6.0;
            Q(i + 3, i)   = q * dt4 / 8.0;
            Q(i + 3, i+3) = q * dt3 / 3.0;
            Q(i + 3, i+6) = q * dt2 / 2.0;
            Q(i + 6, i)   = q * dt3 / 6.0;
            Q(i + 6, i+3) = q * dt2 / 2.0;
            Q(i + 6, i+6) = q * dt;
        }
        return Q;
    }

    Eigen::VectorXd predictState(const Eigen::VectorXd& x, double dt) const noexcept override {
        return transitionMatrix(dt) * x;
    }

    Eigen::MatrixXd predictCovariance(const Eigen::MatrixXd& P, double dt, double q) const noexcept override {
        Eigen::MatrixXd F = transitionMatrix(dt);
        return F * P * F.transpose() + processNoiseQ(dt, q);
    }

    Eigen::VectorXd measurementFunction(const Eigen::VectorXd& x) const noexcept override {
        Eigen::VectorXd z(3);
        double px = x(0), py = x(1), pz = x(2);
        double range = std::sqrt(px*px + py*py + pz*pz);
        if (range > 1e-9) {
            z(0) = std::atan2(py, px);
            z(1) = range;
            z(2) = std::asin(pz / range);
        } else {
            z.setZero();
        }
        return z;
    }

    Eigen::MatrixXd measurementJacobian(const Eigen::VectorXd& x) const noexcept override {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 9);
        double px = x(0), py = x(1), pz = x(2);
        double range2 = px*px + py*py + pz*pz;
        double range = std::sqrt(range2);
        double xy2 = px*px + py*py;
        double xy = std::sqrt(xy2);

        if (range > 1e-9 && xy > 1e-9) {
            H(0, 0) = -py / xy2;
            H(0, 1) =  px / xy2;
            H(0, 2) =  0.0;

            H(1, 0) = px / range;
            H(1, 1) = py / range;
            H(1, 2) = pz / range;

            H(2, 0) = -px * pz / (range2 * xy);
            H(2, 1) = -py * pz / (range2 * xy);
            H(2, 2) =  xy / range2;
        }
        return H;
    }

    Eigen::VectorXd projectState(const Eigen::VectorXd& x) const noexcept override {
        Eigen::VectorXd x_cv(6);
        x_cv.head<6>() = x.head<6>();  // Position and velocity only
        return x_cv;
    }

    Eigen::MatrixXd projectCovariance(const Eigen::MatrixXd& P) const noexcept override {
        return P.topLeftCorner(6, 6);
    }

    Eigen::VectorXd injectState(const Eigen::VectorXd& x_common) const noexcept override {
        Eigen::VectorXd x_ca(9);
        x_ca.head<6>() = x_common;
        x_ca.tail<3>().setZero();  // Zero acceleration
        return x_ca;
    }

    Eigen::MatrixXd injectCovariance(const Eigen::MatrixXd& P_common) const noexcept override {
        Eigen::MatrixXd P_ca = Eigen::MatrixXd::Zero(9, 9);
        P_ca.topLeftCorner(6, 6) = P_common;
        // Add uncertainty for acceleration components
        P_ca(6, 6) = P_ca(7, 7) = P_ca(8, 8) = 10.0;  // Initial accel variance
        return P_ca;
    }
};

/// Coordinated Turn (CT) model - 7D state [x,y,z,vx,vy,vz,omega]
/// Turn rate omega in Z-plane (XY), constant altitude assumption for turn
struct CTModel : MotionModelBase {
    size_t stateDim() const noexcept override { return 7; }
    size_t measDim() const noexcept override { return 3; }

    Eigen::MatrixXd transitionMatrix(double dt) const noexcept override {
        Eigen::MatrixXd F = Eigen::MatrixXd::Identity(7, 7);
        // Will be updated with actual omega in predictState
        return F;
    }

    Eigen::MatrixXd transitionMatrix(double dt, double omega) const noexcept {
        Eigen::MatrixXd F = Eigen::MatrixXd::Identity(7, 7);
        if (std::abs(omega) < 1e-6) {
            // Near-zero turn rate -> CV
            F(0, 3) = F(1, 4) = dt;
            F(2, 5) = dt;
        } else {
            double sin_om_dt = std::sin(omega * dt);
            double cos_om_dt = std::cos(omega * dt);
            double om = omega;

            // x = x + vx/om * sin(om*dt) - vy/om * (1-cos(om*dt))
            F(0, 3) =  sin_om_dt / om;
            F(0, 4) = -(1 - cos_om_dt) / om;
            // y = y + vx/om * (1-cos(om*dt)) + vy/om * sin(om*dt)
            F(1, 3) =  (1 - cos_om_dt) / om;
            F(1, 4) =  sin_om_dt / om;
            // z = z + vz*dt
            F(2, 5) = dt;

            // vx = vx*cos(om*dt) - vy*sin(om*dt)
            F(3, 3) = cos_om_dt;
            F(3, 4) = -sin_om_dt;
            // vy = vx*sin(om*dt) + vy*cos(om*dt)
            F(4, 3) = sin_om_dt;
            F(4, 4) = cos_om_dt;
            // vz unchanged
            F(5, 5) = 1.0;
        }
        return F;
    }

    Eigen::MatrixXd processNoiseQ(double dt, double q) const noexcept override {
        Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(7, 7);
        double dt2 = dt * dt;
        double dt3 = dt2 * dt;
        // Position/velocity noise (similar to CV)
        for (int i = 0; i < 3; ++i) {
            Q(i, i)     = q * dt3 / 3.0;
            Q(i, i + 3) = q * dt2 / 2.0;
            Q(i + 3, i) = q * dt2 / 2.0;
            Q(i + 3, i + 3) = q * dt;
        }
        // Turn rate noise
        Q(6, 6) = q * dt;  // Turn rate variance
        return Q;
    }

    Eigen::VectorXd predictState(const Eigen::VectorXd& x, double dt) const noexcept override {
        double omega = x(6);
        Eigen::MatrixXd F = transitionMatrix(dt, omega);
        Eigen::VectorXd x_pred = F * x;
        // Omega remains constant in CT model
        x_pred(6) = omega;
        return x_pred;
    }

    Eigen::MatrixXd predictCovariance(const Eigen::MatrixXd& P, double dt, double q) const noexcept override {
        // Use average omega for covariance prediction
        double omega = 0.0;  // Will be set from state mean
        Eigen::MatrixXd F = transitionMatrix(dt, omega);
        return F * P * F.transpose() + processNoiseQ(dt, q);
    }

    Eigen::VectorXd measurementFunction(const Eigen::VectorXd& x) const noexcept override {
        Eigen::VectorXd z(3);
        double px = x(0), py = x(1), pz = x(2);
        double range = std::sqrt(px*px + py*py + pz*pz);
        if (range > 1e-9) {
            z(0) = std::atan2(py, px);
            z(1) = range;
            z(2) = std::asin(pz / range);
        } else {
            z.setZero();
        }
        return z;
    }

    Eigen::MatrixXd measurementJacobian(const Eigen::VectorXd& x) const noexcept override {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 7);
        double px = x(0), py = x(1), pz = x(2);
        double range2 = px*px + py*py + pz*pz;
        double range = std::sqrt(range2);
        double xy2 = px*px + py*py;
        double xy = std::sqrt(xy2);

        if (range > 1e-9 && xy > 1e-9) {
            H(0, 0) = -py / xy2;
            H(0, 1) =  px / xy2;
            H(0, 2) =  0.0;

            H(1, 0) = px / range;
            H(1, 1) = py / range;
            H(1, 2) = pz / range;

            H(2, 0) = -px * pz / (range2 * xy);
            H(2, 1) = -py * pz / (range2 * xy);
            H(2, 2) =  xy / range2;
        }
        // H(*, 6) = 0 (measurement doesn't depend on turn rate directly)
        return H;
    }

    Eigen::VectorXd projectState(const Eigen::VectorXd& x) const noexcept override {
        Eigen::VectorXd x_cv(6);
        x_cv.head<6>() = x.head<6>();
        return x_cv;
    }

    Eigen::MatrixXd projectCovariance(const Eigen::MatrixXd& P) const noexcept override {
        return P.topLeftCorner(6, 6);
    }

    Eigen::VectorXd injectState(const Eigen::VectorXd& x_common) const noexcept override {
        Eigen::VectorXd x_ct(7);
        x_ct.head<6>() = x_common;
        x_ct(6) = 0.0;  // Zero initial turn rate
        return x_ct;
    }

    Eigen::MatrixXd injectCovariance(const Eigen::MatrixXd& P_common) const noexcept override {
        Eigen::MatrixXd P_ct = Eigen::MatrixXd::Zero(7, 7);
        P_ct.topLeftCorner(6, 6) = P_common;
        P_ct(6, 6) = 0.01;  // Initial turn rate variance (rad^2/s^2)
        return P_ct;
    }
};

/// Singer Model - 9D state [x,y,z,vx,vy,vz,ax,ay,az]
/// Exponentially correlated acceleration with time constant tau
/// Acceleration follows: da/dt = -1/tau * a + w(t)
struct SingerModel : MotionModelBase {
    SingerModel(double tau = 10.0) : tau_(tau) {}
    
    size_t stateDim() const noexcept override { return 9; }
    size_t measDim() const noexcept override { return 3; }

    Eigen::MatrixXd transitionMatrix(double dt) const noexcept override {
        Eigen::MatrixXd F = Eigen::MatrixXd::Identity(9, 9);
        double alpha = 1.0 / tau_;
        double exp_alpha_dt = std::exp(-alpha * dt);
        
        for (int i = 0; i < 3; ++i) {
            // Position
            F(i, i + 3) = dt;
            F(i, i + 6) = (alpha * dt - 1.0 + exp_alpha_dt) / (alpha * alpha);
            
            // Velocity
            F(i + 3, i + 6) = (1.0 - exp_alpha_dt) / alpha;
            
            // Acceleration
            F(i + 6, i + 6) = exp_alpha_dt;
        }
        return F;
    }

    Eigen::MatrixXd processNoiseQ(double dt, double q) const noexcept override {
        Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(9, 9);
        double alpha = 1.0 / tau_;
        double exp_alpha_dt = std::exp(-alpha * dt);
        double exp_2alpha_dt = std::exp(-2.0 * alpha * dt);
        
        // Singer process noise coefficients
        for (int i = 0; i < 3; ++i) {
            // Position variance
            Q(i, i) = q / (alpha * alpha * alpha * alpha) * 
                (dt - 2.0 * (1.0 - exp_alpha_dt) / alpha + 
                 (1.0 - exp_2alpha_dt) / (2.0 * alpha) + 
                 2.0 * (1.0 - exp_alpha_dt) * (1.0 + exp_alpha_dt) / (alpha * alpha));
            
            // Velocity variance
            Q(i + 3, i + 3) = q / (alpha * alpha) * 
                (dt - 2.0 * (1.0 - exp_alpha_dt) / alpha + 
                 (1.0 - exp_2alpha_dt) / (2.0 * alpha));
            
            // Acceleration variance
            Q(i + 6, i + 6) = q * (1.0 - exp_2alpha_dt) / (2.0 * alpha);
            
            // Cross terms
            Q(i, i + 3) = Q(i + 3, i) = q / (alpha * alpha * alpha) *
                (dt * dt / 2.0 - (1.0 - exp_alpha_dt) * (1.0 + exp_alpha_dt) / (alpha * alpha) +
                 (1.0 - exp_2alpha_dt) / (2.0 * alpha * alpha));
            
            Q(i, i + 6) = Q(i + 6, i) = q / (alpha * alpha * alpha) *
                ((1.0 - exp_alpha_dt) * (1.0 + exp_alpha_dt) / alpha -
                 (1.0 - exp_2alpha_dt) / (2.0 * alpha));
            
            Q(i + 3, i + 6) = Q(i + 6, i + 3) = q / (alpha * alpha) *
                ((1.0 - exp_alpha_dt) * (1.0 + exp_alpha_dt) -
                 (1.0 - exp_2alpha_dt) / 2.0);
        }
        return Q;
    }

    Eigen::VectorXd predictState(const Eigen::VectorXd& x, double dt) const noexcept override {
        return transitionMatrix(dt) * x;
    }

    Eigen::MatrixXd predictCovariance(const Eigen::MatrixXd& P, double dt, double q) const noexcept override {
        Eigen::MatrixXd F = transitionMatrix(dt);
        return F * P * F.transpose() + processNoiseQ(dt, q);
    }

    Eigen::VectorXd measurementFunction(const Eigen::VectorXd& x) const noexcept override {
        Eigen::VectorXd z(3);
        double px = x(0), py = x(1), pz = x(2);
        double range = std::sqrt(px*px + py*py + pz*pz);
        if (range > 1e-9) {
            z(0) = std::atan2(py, px);
            z(1) = range;
            z(2) = std::asin(pz / range);
        } else {
            z.setZero();
        }
        return z;
    }

    Eigen::MatrixXd measurementJacobian(const Eigen::VectorXd& x) const noexcept override {
        Eigen::MatrixXd H = Eigen::MatrixXd::Zero(3, 9);
        double px = x(0), py = x(1), pz = x(2);
        double range2 = px*px + py*py + pz*pz;
        double range = std::sqrt(range2);
        double xy2 = px*px + py*py;
        double xy = std::sqrt(xy2);

        if (range > 1e-9 && xy > 1e-9) {
            // Azimuth
            H(0, 0) = -py / xy2;
            H(0, 1) =  px / xy2;
            H(0, 2) =  0.0;
            
            // Range
            H(1, 0) = px / range;
            H(1, 1) = py / range;
            H(1, 2) = pz / range;
            
            // Elevation
            H(2, 0) = -px * pz / (range2 * xy);
            H(2, 1) = -py * pz / (range2 * xy);
            H(2, 2) =  xy / range2;
        }
        // Acceleration components don't affect measurement directly
        return H;
    }

    Eigen::VectorXd projectState(const Eigen::VectorXd& x) const noexcept override {
        Eigen::VectorXd x_cv(6);
        x_cv.head<6>() = x.head<6>();  // Position and velocity only
        return x_cv;
    }

    Eigen::MatrixXd projectCovariance(const Eigen::MatrixXd& P) const noexcept override {
        return P.topLeftCorner(6, 6);
    }

    Eigen::VectorXd injectState(const Eigen::VectorXd& x_common) const noexcept override {
        Eigen::VectorXd x_singer(9);
        x_singer.head<6>() = x_common;
        x_singer.tail<3>().setZero();  // Zero initial acceleration
        return x_singer;
    }

    Eigen::MatrixXd injectCovariance(const Eigen::MatrixXd& P_common) const noexcept override {
        Eigen::MatrixXd P_singer = Eigen::MatrixXd::Zero(9, 9);
        P_singer.topLeftCorner(6, 6) = P_common;
        // Add uncertainty for acceleration components
        double alpha = 1.0 / tau_;
        double accel_var = q_default_ / (2.0 * alpha);  // Steady-state acceleration variance
        // Ensure positive definite
        accel_var = std::max(accel_var, 1e-3);
        P_singer(6, 6) = P_singer(7, 7) = P_singer(8, 8) = accel_var;
        return P_singer;
    }

    void setTau(double tau) { tau_ = tau; }
    double tau() const { return tau_; }
    
    void setDefaultQ(double q) { q_default_ = q; }
    double defaultQ() const { return q_default_; }

private:
    double tau_ = 10.0;      // Maneuver time constant (seconds)
    double q_default_ = 1.0; // Default process noise
};

// ============================================================================
// IMM Filter
// ============================================================================

/// IMM configuration
struct IMMConfig {
    // Model transition probability matrix (row-stochastic, size = num_models)
    Eigen::MatrixXd markov_matrix;

    // Process noise for each model
    std::vector<double> process_noise_q;

    // Initial model probabilities
    std::vector<double> initial_mu;

    // Measurement noise (shared)
    MeasurementNoise meas_noise;

    // Radar period
    double dt = 10.0;

    // Number of models
    size_t num_models = NUM_MODELS;

    IMMConfig() = default;

    explicit IMMConfig(size_t n_models) : num_models(n_models) {
        markov_matrix = Eigen::MatrixXd::Identity(n_models, n_models) * 0.9;
        markov_matrix += Eigen::MatrixXd::Constant(n_models, n_models, 0.1 / (n_models - 1));
        for (size_t i = 0; i < n_models; ++i) markov_matrix(i, i) = 0.9;
        
        process_noise_q.assign(n_models, 0.5);
        initial_mu.assign(n_models, 1.0 / n_models);
        initial_mu[0] = 0.8;  // CV gets higher initial prob
        for (size_t i = 1; i < n_models; ++i) initial_mu[i] = 0.2 / (n_models - 1);
    }

    static IMMConfig defaults() {
        IMMConfig cfg(NUM_MODELS);
        // Default Singer parameters
        if (cfg.num_models >= 4) {
            cfg.process_noise_q[3] = 1.0;  // Singer maneuver intensity
            // Initial model probs: CV=0.6, CA=0.1, CT=0.1, Singer=0.2
            cfg.initial_mu = {0.6, 0.1, 0.1, 0.2};
        }
        return cfg;
    }
};

/// Model-conditional state estimate
struct ModelState {
    Eigen::VectorXd x;      // State vector (model-specific dimension)
    Eigen::MatrixXd P;      // Covariance (model-specific dimension)
    double likelihood = 0;  // Measurement likelihood
    double mu = 0;          // Model probability
};

/// IMM filter for radar tracking with multiple motion models
class IMMFilter {
public:
    explicit IMMFilter(const IMMConfig& cfg = IMMConfig::defaults())
        : cfg_(cfg), initialized_(false) {
        size_t n = cfg_.num_models;
        models_.resize(n);
        
        // Factory for creating models - extensible
        static std::unordered_map<MotionModel, std::function<std::unique_ptr<MotionModelBase>()>> model_factory = {
            {MotionModel::CV, []() { return std::make_unique<CVModel>(); }},
            {MotionModel::CA, []() { return std::make_unique<CAModel>(); }},
            {MotionModel::CT, []() { return std::make_unique<CTModel>(); }},
            {MotionModel::SINGER, []() { return std::make_unique<SingerModel>(); }}
        };
        
        // Default model order: CV, CA, CT, Singer
        std::vector<MotionModel> default_order = {MotionModel::CV, MotionModel::CA, MotionModel::CT, MotionModel::SINGER};
        
        for (size_t i = 0; i < n && i < default_order.size(); ++i) {
            auto it = model_factory.find(default_order[i]);
            if (it != model_factory.end()) {
                models_[i] = it->second();
            }
        }
        
        model_states_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            if (models_[i]) {
                model_states_[i].x = Eigen::VectorXd(models_[i]->stateDim());
                model_states_[i].P = Eigen::MatrixXd::Zero(models_[i]->stateDim(), models_[i]->stateDim());
            }
            model_states_[i].mu = (i < cfg_.initial_mu.size()) ? cfg_.initial_mu[i] : 1.0 / n;
        }
    }

    /// Initialize from first polar measurement
    void init(const Measurement& z, double timestamp) {
        Eigen::Vector3d pos = polarToCartesian(z);

        // Initialize each model
        size_t n = cfg_.num_models;
        for (size_t i = 0; i < n; ++i) {
            Eigen::VectorXd x_cv(6);
            x_cv << pos(0), pos(1), pos(2), 0, 0, 0;
            model_states_[i].x = models_[i]->injectState(x_cv);
            model_states_[i].P = models_[i]->injectCovariance(
                [&]() {
                    Eigen::MatrixXd P = Eigen::MatrixXd::Zero(6, 6);
                    P.diagonal() << 1e6, 1e6, 1e6, 1e4, 1e4, 1e4;
                    return P;
                }());
            model_states_[i].mu = cfg_.initial_mu[i];
            model_states_[i].likelihood = 1.0;
        }

        last_timestamp_ = timestamp;
        initialized_ = true;
    }

    /// Full IMM cycle: interact -> predict -> update -> combine
    void step(const Measurement& z, double timestamp) {
        if (!initialized_) {
            init(z, timestamp);
            return;
        }

        double dt = timestamp - last_timestamp_;
        if (dt <= 0) return;

        // 1. INTERACTION (Mixing)
        interaction();

        // 2. MODEL-CONDITIONAL PREDICTION
        size_t n = cfg_.num_models;
        for (size_t i = 0; i < n; ++i) {
            predictModel(i, dt);
        }

        // 3. MODEL-CONDITIONAL UPDATE
        for (size_t i = 0; i < n; ++i) {
            updateModel(i, z);
        }

        // 4. COMBINE (Compute overall estimate)
        combine();

        last_timestamp_ = timestamp;
    }

    /// Predict only (no measurement update)
    void predict(double timestamp) {
        if (!initialized_) return;
        double dt = timestamp - last_timestamp_;
        if (dt <= 0) return;

        interaction();
        size_t n = cfg_.num_models;
        for (size_t i = 0; i < n; ++i) {
            predictModel(i, dt);
        }
        combine();
        last_timestamp_ = timestamp;
    }

    /// Update only (assumes prediction already done)
    void update(const Measurement& z) {
        if (!initialized_) return;
        size_t n = cfg_.num_models;
        for (size_t i = 0; i < n; ++i) {
            updateModel(i, z);
        }
        combine();
    }

    /// Get combined state (6D CV format)
    [[nodiscard]] State combinedState() const noexcept {
        State x_combined = State::Zero();
        if (!initialized_) return x_combined;
        size_t n = cfg_.num_models;
        for (size_t i = 0; i < n; ++i) {
            Eigen::VectorXd x_proj = models_[i]->projectState(model_states_[i].x);
            x_combined += model_states_[i].mu * x_proj;
        }
        return x_combined;
    }

    /// Get combined covariance (6x6)
    [[nodiscard]] Covariance combinedCovariance() const noexcept {
        Covariance P_combined = Covariance::Zero();
        if (!initialized_) return P_combined;

        State x_combined = combinedState();
        size_t n = cfg_.num_models;
        for (size_t i = 0; i < n; ++i) {
            Eigen::VectorXd x_proj = models_[i]->projectState(model_states_[i].x);
            Eigen::MatrixXd P_proj = models_[i]->projectCovariance(model_states_[i].P);

            Eigen::VectorXd dx = x_proj - x_combined;
            P_combined += model_states_[i].mu * (P_proj + dx * dx.transpose());
        }
        return P_combined;
    }

    /// Get model probabilities
    [[nodiscard]] std::vector<double> modelProbabilities() const noexcept {
        size_t n = cfg_.num_models;
        std::vector<double> mu(n);
        for (size_t i = 0; i < n; ++i) mu[i] = model_states_[i].mu;
        return mu;
    }

    /// Get Cartesian position (from combined estimate)
    [[nodiscard]] Eigen::Vector3d position() const noexcept {
        return combinedState().head<3>();
    }

    /// Get Cartesian velocity (from combined estimate)
    [[nodiscard]] Eigen::Vector3d velocity() const noexcept {
        return combinedState().tail<3>();
    }

    /// Get predicted polar measurement
    [[nodiscard]] Measurement predictedMeasurement() const noexcept {
        return h(combinedState());
    }

    /// Check if initialized
    [[nodiscard]] bool isInitialized() const noexcept { return initialized_; }

private:
    // Interaction (mixing) step
    void interaction() {
        size_t n = cfg_.num_models;
        // Compute mixing probabilities: mu_{j|i} = p_{ji} * mu_j / c_i
        Eigen::MatrixXd mixing_prob = Eigen::MatrixXd::Zero(n, n);
        Eigen::VectorXd c = Eigen::VectorXd::Zero(n);

        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                c(i) += cfg_.markov_matrix(j, i) * model_states_[j].mu;
            }
        }

        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                mixing_prob(j, i) = (c(i) > 1e-12)
                    ? cfg_.markov_matrix(j, i) * model_states_[j].mu / c(i)
                    : (i == j ? 1.0 : 0.0);
            }
        }

        // Mix states and covariances
        for (size_t i = 0; i < n; ++i) {
            size_t dim_i = models_[i]->stateDim();
            Eigen::VectorXd x_mixed = Eigen::VectorXd::Zero(dim_i);
            Eigen::MatrixXd P_mixed = Eigen::MatrixXd::Zero(dim_i, dim_i);

            for (size_t j = 0; j < n; ++j) {
                // Project model j state to model i space
                Eigen::VectorXd x_j_proj = models_[i]->injectState(models_[j]->projectState(model_states_[j].x));
                Eigen::MatrixXd P_j_proj = models_[i]->injectCovariance(models_[j]->projectCovariance(model_states_[j].P));

                double mu_ji = mixing_prob(j, i);
                x_mixed += mu_ji * x_j_proj;
            }

            for (size_t j = 0; j < n; ++j) {
                Eigen::VectorXd x_j_proj = models_[i]->injectState(models_[j]->projectState(model_states_[j].x));
                Eigen::MatrixXd P_j_proj = models_[i]->injectCovariance(models_[j]->projectCovariance(model_states_[j].P));

                double mu_ji = mixing_prob(j, i);
                Eigen::VectorXd dx = x_j_proj - x_mixed;
                P_mixed += mu_ji * (P_j_proj + dx * dx.transpose());
            }

            model_states_[i].x = x_mixed;
            model_states_[i].P = P_mixed;
        }
    }

    // Predict step for one model
    void predictModel(size_t i, double dt) {
        model_states_[i].x = models_[i]->predictState(model_states_[i].x, dt);
        model_states_[i].P = models_[i]->predictCovariance(model_states_[i].P, dt, cfg_.process_noise_q[i]);
    }

    // Update step for one model
    void updateModel(size_t i, const Measurement& z) {
        Eigen::MatrixXd H = models_[i]->measurementJacobian(model_states_[i].x);
        Eigen::VectorXd z_pred = models_[i]->measurementFunction(model_states_[i].x);
        Eigen::MatrixXd R = cfg_.meas_noise.R();

        // Innovation
        Eigen::VectorXd y = z - z_pred;
        // Normalize azimuth
        y(0) = std::atan2(std::sin(y(0)), std::cos(y(0)));
        // Normalize elevation
        y(2) = std::max(-M_PI/2, std::min(M_PI/2, y(2)));

        Eigen::MatrixXd S = H * model_states_[i].P * H.transpose() + R;
        Eigen::MatrixXd K = model_states_[i].P * H.transpose() * S.inverse();

        model_states_[i].x = model_states_[i].x + K * y;
        
        // Joseph form for covariance update (more numerically stable)
        Eigen::MatrixXd I_KH = Eigen::MatrixXd::Identity(model_states_[i].P.rows(), model_states_[i].P.cols()) - K * H;
        model_states_[i].P = I_KH * model_states_[i].P * I_KH.transpose() + K * R * K.transpose();

        // Likelihood: p(z|model_i) = N(y; 0, S)
        double det_S = S.determinant();
        if (det_S > 0) {
            model_states_[i].likelihood = std::exp(-0.5 * y.transpose() * S.inverse() * y) / std::sqrt(std::pow(2*M_PI, 3) * det_S);
        } else {
            model_states_[i].likelihood = 1e-100;
        }
    }

    // Combine step: update model probabilities
    void combine() {
        size_t n = cfg_.num_models;
        // Update model probabilities using likelihoods and Markov matrix
        Eigen::VectorXd c = Eigen::VectorXd::Zero(n);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < n; ++j) {
                c(i) += cfg_.markov_matrix(j, i) * model_states_[j].mu;
            }
        }

        Eigen::VectorXd mu_new = Eigen::VectorXd::Zero(n);
        double sum = 0;
        for (size_t i = 0; i < n; ++i) {
            mu_new(i) = model_states_[i].likelihood * c(i);
            sum += mu_new(i);
        }

        if (sum > 0) {
            mu_new /= sum;
        } else {
            mu_new = Eigen::VectorXd::Constant(n, 1.0 / n);
        }

        for (size_t i = 0; i < n; ++i) {
            model_states_[i].mu = mu_new(i);
        }
    }

    IMMConfig cfg_;
    std::vector<std::unique_ptr<MotionModelBase>> models_;
    std::vector<ModelState> model_states_;
    double last_timestamp_ = 0.0;
    bool initialized_ = false;
};

}  // namespace radar_ekf

#endif  // RADAR_EKF_IMM_HPP