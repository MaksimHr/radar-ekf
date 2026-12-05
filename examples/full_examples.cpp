#include <radar_ekf/radar_ekf.hpp>
#include <radar_ekf/imm.hpp>
#include <radar_ekf/jpda.hpp>
#include <radar_ekf/mht.hpp>
#include <iostream>
#include <vector>
#include <random>
#include <chrono>

using namespace radar_ekf;
using namespace std;

// ============================================================================
// Example 1: Basic EKF - Single target tracking
// ============================================================================
void example_basic_ekf() {
    cout << "=== Example 1: Basic EKF ===" << endl;
    
    // Configure EKF
    RadarEKF::Config cfg;
    cfg.process_noise.q = 0.5;           // Process noise (m^2/s^3)
    cfg.meas_noise.sigma_azimuth = 0.5 * M_PI / 180;   // 0.5 deg
    cfg.meas_noise.sigma_range = 50.0;                  // 50 m
    cfg.meas_noise.sigma_elevation = 0.5 * M_PI / 180;  // 0.5 deg
    cfg.dt = 10.0;  // 10 second radar period
    
    RadarEKF ekf(cfg);
    
    // Simulate a target at 10km range, 30 deg azimuth, 5 deg elevation
    // Moving at 100 m/s in XY plane
    Eigen::Vector3d true_pos(8660.0, 5000.0, 872.0);  // ~10km range
    Eigen::Vector3d true_vel(50.0, 86.6, 0.0);        // ~100 m/s at 60 deg
    
    // Initial measurement (with noise)
    std::mt19937 rng(42);
    std::normal_distribution<double> az_noise(0, cfg.meas_noise.sigma_azimuth);
    std::normal_distribution<double> rng_noise(0, cfg.meas_noise.sigma_range);
    std::normal_distribution<double> el_noise(0, cfg.meas_noise.sigma_elevation);
    
    Measurement z;
    z(0) = atan2(true_pos.y(), true_pos.x()) + az_noise(rng);
    z(1) = true_pos.norm() + rng_noise(rng);
    z(2) = asin(true_pos.z() / true_pos.norm()) + el_noise(rng);
    
    // Initialize EKF
    ekf.init(z, 0.0);
    
    cout << "Initial position estimate: " << ekf.position().transpose() << endl;
    cout << "True position: " << true_pos.transpose() << endl;
    
    // Track for 60 seconds
    for (int step = 1; step <= 6; ++step) {
        double timestamp = step * 10.0;
        
        // Propagate true target
        true_pos += true_vel * 10.0;
        
        // Generate measurement
        z(0) = atan2(true_pos.y(), true_pos.x()) + az_noise(rng);
        z(1) = true_pos.norm() + rng_noise(rng);
        z(2) = asin(true_pos.z() / true_pos.norm()) + el_noise(rng);
        
        // EKF step
        ekf.step(z, timestamp);
        
        cout << "Step " << step << ": est_pos=" << ekf.position().transpose()
             << " true_pos=" << true_pos.transpose()
             << " err=" << (ekf.position() - true_pos).norm() << "m" << endl;
    }
    cout << endl;
}

// ============================================================================
// Example 2: IMM - Maneuvering target tracking
// ============================================================================
void example_imm_maneuvering() {
    cout << "=== Example 2: IMM - Maneuvering Target ===" << endl;
    
    // Configure IMM with 4 models
    IMMConfig cfg = IMMConfig::defaults();
    cfg.process_noise_q = {0.1, 1.0, 0.5, 1.0};  // CV, CA, CT, Singer
    cfg.initial_mu = {0.6, 0.1, 0.1, 0.2};
    
    // Markov matrix: high self-transition, low cross-transition
    cfg.markov_matrix = Eigen::MatrixXd::Identity(4, 4) * 0.95;
    cfg.markov_matrix += Eigen::MatrixXd::Constant(4, 4, 0.05 / 3.0);
    
    IMMFilter imm(cfg);
    
    // Simulate: straight -> turn -> straight -> accelerate
    Eigen::Vector3d pos(10000, 0, 3000);
    Eigen::Vector3d vel(200, 0, 0);
    
    std::mt19937 rng(42);
    std::normal_distribution<double> az_noise(0, 0.5 * M_PI / 180);
    std::normal_distribution<double> rng_noise(0, 50.0);
    std::normal_distribution<double> el_noise(0, 0.5 * M_PI / 180);
    
    Measurement z;
    z(0) = atan2(pos.y(), pos.x()) + az_noise(rng);
    z(1) = pos.norm() + rng_noise(rng);
    z(2) = asin(pos.z() / pos.norm()) + el_noise(rng);
    
    imm.init(z, 0.0);
    
    cout << "Phase 1: Constant velocity (10 steps)" << endl;
    for (int i = 0; i < 10; ++i) {
        pos += vel * 1.0;
        z(0) = atan2(pos.y(), pos.x()) + az_noise(rng);
        z(1) = pos.norm() + rng_noise(rng);
        z(2) = asin(pos.z() / pos.norm()) + el_noise(rng);
        imm.step(z, i + 1);
    }
    
    auto mu = imm.modelProbabilities();
    cout << "After CV: CV=" << mu[0] << " CA=" << mu[1] 
         << " CT=" << mu[2] << " Singer=" << mu[3] << endl;
    
    cout << "Phase 2: Coordinated turn (15 steps, omega=0.1 rad/s)" << endl;
    double omega = 0.1;
    for (int i = 0; i < 15; ++i) {
        double vx_new = vel.x() * cos(omega) - vel.y() * sin(omega);
        double vy_new = vel.x() * sin(omega) + vel.y() * cos(omega);
        vel = Eigen::Vector3d(vx_new, vy_new, vel.z());
        pos += vel;
        
        z(0) = atan2(pos.y(), pos.x()) + az_noise(rng);
        z(1) = pos.norm() + rng_noise(rng);
        z(2) = asin(pos.z() / pos.norm()) + el_noise(rng);
        imm.step(z, 11 + i);
    }
    
    mu = imm.modelProbabilities();
    cout << "During turn: CV=" << mu[0] << " CA=" << mu[1] 
         << " CT=" << mu[2] << " Singer=" << mu[3] << endl;
    
    cout << "Phase 3: Acceleration (10 steps, 5 m/s^2 along velocity)" << endl;
    Eigen::Vector3d accel = vel.normalized() * 5.0;
    for (int i = 0; i < 10; ++i) {
        vel += accel;
        pos += vel;
        
        z(0) = atan2(pos.y(), pos.x()) + az_noise(rng);
        z(1) = pos.norm() + rng_noise(rng);
        z(2) = asin(pos.z() / pos.norm()) + el_noise(rng);
        imm.step(z, 26 + i);
    }
    
    mu = imm.modelProbabilities();
    cout << "During accel: CV=" << mu[0] << " CA=" << mu[1] 
         << " CT=" << mu[2] << " Singer=" << mu[3] << endl;
    
    cout << "Final position error: " << (imm.position() - pos).norm() << "m" << endl;
    cout << endl;
}

// ============================================================================
// Example 3: JPDA - Multi-target with clutter
// ============================================================================
void example_jpda_multi_target() {
    cout << "=== Example 3: JPDA - Multi-target with Clutter ===" << endl;
    
    JPDAConfig cfg = JPDAConfig::defaults();
    cfg.Pd = 0.95;
    cfg.lambda_fa = 1e-6;
    cfg.use_clustering = true;
    cfg.min_hits_for_confirm = 2;
    JPDATracker jpda(cfg);
    
    std::mt19937 rng(42);
    std::normal_distribution<double> az_noise(0, 0.5 * M_PI / 180);
    std::normal_distribution<double> rng_noise(0, 50.0);
    std::normal_distribution<double> el_noise(0, 0.5 * M_PI / 180);
    std::uniform_real_distribution<double> fa_az(-M_PI, M_PI);
    std::uniform_real_distribution<double> fa_range(500, 15000);
    std::uniform_real_distribution<double> fa_el(-M_PI/2, M_PI/2);
    
    // 4 targets with different motions
    struct Target {
        Eigen::Vector3d pos, vel;
        bool maneuvering;
        double omega;
    };
    vector<Target> targets = {
        {{8000, 0, 2000}, {150, 0, 0}, false, 0},
        {{0, 8000, 2000}, {0, 150, 0}, false, 0},
        {{-6000, 0, 2000}, {-100, 0, 0}, false, 0},
        {{4000, 0, 2000}, {50, 0, 0}, true, 0.05},
    };
    
    // Initialize
    double timestamp = 0.0;
    for (const auto& t : targets) {
        Measurement z;
        z(0) = atan2(t.pos.y(), t.pos.x());
        z(1) = t.pos.norm();
        z(2) = asin(t.pos.z() / t.pos.norm());
        vector<MeasurementData> meas = {{z, 0.0, 0, true}};
        jpda.process(meas, 0.0);
    }
    
    // Track for 30 seconds
    for (int step = 1; step <= 30; ++step) {
        timestamp = step;
        vector<MeasurementData> meas;
        
        // True target measurements
        for (auto& t : targets) {
            if (t.maneuvering) {
                double vx_new = t.vel.x() * cos(t.omega) - t.vel.y() * sin(t.omega);
                double vy_new = t.vel.x() * sin(t.omega) + t.vel.y() * cos(t.omega);
                t.vel = Eigen::Vector3d(vx_new, vy_new, t.vel.z());
            }
            t.pos += t.vel;
            
            Measurement z;
            z(0) = atan2(t.pos.y(), t.pos.x()) + az_noise(rng);
            z(1) = t.pos.norm() + rng_noise(rng);
            z(2) = asin(t.pos.z() / t.pos.norm()) + el_noise(rng);
            meas.push_back({z, timestamp, 0, true});
        }
        
        // Add clutter
        int n_clutter = std::poisson_distribution<int>(3)(rng);
        for (int i = 0; i < n_clutter; ++i) {
            Measurement z;
            z(0) = fa_az(rng);
            z(1) = fa_range(rng);
            z(2) = fa_el(rng);
            meas.push_back({z, timestamp, 0, true});
        }
        
        jpda.process(meas, timestamp);
        
        if (step % 5 == 0) {
            auto tracks = jpda.confirmedTracks();
            cout << "Step " << step << ": " << tracks.size() << " confirmed tracks, "
                 << meas.size() << " measurements (" << targets.size() << " targets + clutter)" << endl;
        }
    }
    
    auto tracks = jpda.confirmedTracks();
    cout << "Final: " << tracks.size() << " confirmed tracks" << endl;
    for (const auto& t : tracks) {
        cout << "  Track " << t.id << ": pos=" << t.ekf.position().transpose()
             << " hits=" << t.hit_count << endl;
    }
    cout << endl;
}

// ============================================================================
// Example 4: MHT - Crossing targets with false alarms
// ============================================================================
void example_mht_crossing() {
    cout << "=== Example 4: MHT - Crossing Targets ===" << endl;
    
    MHTConfig cfg = MHTConfig::defaults();
    cfg.max_tracks = 20;
    cfg.max_hypotheses_per_track = 100;
    cfg.max_global_hypotheses = 200;
    cfg.min_hits_for_confirm = 2;
    cfg.Pd = 0.9;
    cfg.lambda_fa = 1e-5;
    MHTTracker mht(cfg);
    
    std::mt19937 rng(42);
    std::normal_distribution<double> az_noise(0, 0.5 * M_PI / 180);
    std::normal_distribution<double> rng_noise(0, 50.0);
    std::normal_distribution<double> el_noise(0, 0.5 * M_PI / 180);
    std::uniform_real_distribution<double> fa_az(-M_PI, M_PI);
    std::uniform_real_distribution<double> fa_range(500, 15000);
    std::uniform_real_distribution<double> fa_el(-M_PI/2, M_PI/2);
    
    // Two crossing targets
    Eigen::Vector3d pos1(-5000, 0, 3000), vel1(200, 0, 0);
    Eigen::Vector3d pos2(0, -5000, 3000), vel2(0, 200, 0);
    
    double timestamp = 0.0;
    std::poisson_distribution<int> clutter_dist(2);
    
    for (int step = 0; step < 25; ++step) {
        timestamp = step;
        
        // Propagate targets
        pos1 += vel1;
        pos2 += vel2;
        
        vector<MeasurementData> meas;
        
        // Target 1
        Measurement z1;
        z1(0) = atan2(pos1.y(), pos1.x()) + std::normal_distribution<double>(0, 0.5 * M_PI / 180)(rng);
        z1(1) = pos1.norm() + std::normal_distribution<double>(0, 50.0)(rng);
        z1(2) = asin(pos1.z() / pos1.norm()) + std::normal_distribution<double>(0, 0.5 * M_PI / 180)(rng);
        meas.push_back({z1, timestamp, 0, true});
        
        // Target 2
        Measurement z2;
        z2(0) = atan2(pos2.y(), pos2.x());
        z2(1) = pos2.norm();
        z2(2) = asin(pos2.z() / pos2.norm());
        z2(0) += std::normal_distribution<double>(0, 0.5 * M_PI / 180)(rng);
        z2(1) += std::normal_distribution<double>(0, 50.0)(rng);
        z2(2) += std::normal_distribution<double>(0, 0.5 * M_PI / 180)(rng);
        meas.push_back({z2, timestamp, 0, true});
        
        // Add false alarms
        int n_fa = std::poisson_distribution<int>(2)(rng);
        for (int i = 0; i < n_fa; ++i) {
            Measurement z;
            z(0) = std::uniform_real_distribution<double>(-M_PI, M_PI)(rng);
            z(1) = std::uniform_real_distribution<double>(1000, 20000)(rng);
            z(2) = std::uniform_real_distribution<double>(-M_PI/2, M_PI/2)(rng);
            meas.push_back({z, timestamp, 0, true});
        }
        
        mht.process(meas, timestamp);
        
        if (step % 5 == 0) {
            auto tracks = mht.confirmedTracks();
            cout << "Step " << step << ": " << tracks.size() << " confirmed tracks" << endl;
            for (const auto& t : tracks) {
                cout << "  Track " << t.id << ": pos=" << t.best_state.head<3>().transpose()
                     << " prob=" << t.best_prob << endl;
            }
        }
    }
    
    auto tracks = mht.confirmedTracks();
    cout << "Final: " << tracks.size() << " confirmed tracks" << endl;
    for (const auto& t : tracks) {
        cout << "  Track " << t.id << ": pos=" << t.best_state.head<3>().transpose()
             << " vel=" << t.best_state.tail<3>().transpose() << endl;
    }
    cout << endl;
}

// ============================================================================
// Example 5: Stress test - 50 targets with JPDA
// ============================================================================
void example_stress_50_targets() {
    cout << "=== Example 5: Stress Test - 50 Targets ===" << endl;
    
    JPDAConfig cfg = JPDAConfig::defaults();
    cfg.max_tracks = 100;
    cfg.min_hits_for_confirm = 2;
    cfg.use_clustering = true;
    cfg.Pd = 0.95;
    cfg.lambda_fa = 1e-6;
    JPDATracker jpda(cfg);
    
    std::mt19937 rng(42);
    std::normal_distribution<double> az_noise(0, 0.5 * M_PI / 180);
    std::normal_distribution<double> rng_noise(0, 50.0);
    std::normal_distribution<double> el_noise(0, 0.5 * M_PI / 180);
    
    // Create 50 targets in grid
    struct Target { Eigen::Vector3d pos, vel; };
    vector<Target> targets;
    for (int i = 0; i < 10; ++i) {
        for (int j = 0; j < 5; ++j) {
            targets.push_back({
                {double(i * 2000 - 9000), double(j * 2000 - 4000), 5000},
                {double(100 + i * 10), double(50 + j * 5), 0}
            });
        }
    }
    
    double timestamp = 0.0;
    double dt = 1.0;
    
    // Initialize
    for (const auto& t : targets) {
        Measurement z;
        z(0) = atan2(t.pos.y(), t.pos.x());
        z(1) = t.pos.norm();
        z(2) = asin(t.pos.z() / t.pos.norm());
        vector<MeasurementData> meas = {{z, 0.0, 0, true}};
        jpda.process(meas, 0.0);
    }
    
    auto start = std::chrono::high_resolution_clock::now();
    
    for (int step = 1; step <= 20; ++step) {
        double timestamp = step;
        vector<MeasurementData> meas;
        
        for (auto& t : targets) {
            t.pos += t.vel * dt;
            
            Measurement z;
            z(0) = atan2(t.pos.y(), t.pos.x()) + std::normal_distribution<double>(0, 0.5 * M_PI / 180)(rng);
            z(1) = t.pos.norm() + std::normal_distribution<double>(0, 50.0)(rng);
            z(2) = asin(t.pos.z() / t.pos.norm()) + std::normal_distribution<double>(0, 0.5 * M_PI / 180)(rng);
            meas.push_back({z, timestamp, 0, true});
        }
        
        jpda.process(meas, timestamp);
        
        if (step % 5 == 0) {
            auto tracks = jpda.confirmedTracks();
            cout << "Step " << step << ": " << tracks.size() << " confirmed tracks" << endl;
        }
    }
    
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    auto tracks = jpda.confirmedTracks();
    cout << "Final: " << tracks.size() << "/50 targets tracked" << endl;
    cout << "Time: " << duration.count() << "ms for 20 steps (50 targets)" << endl;
    cout << "Avg per step: " << duration.count() / 20.0 << "ms" << endl;
    cout << endl;
}

// ============================================================================
// Example 6: CLI Usage Demo (via C++)
// ============================================================================
void example_cli_usage() {
    cout << "=== Example 6: CLI Usage ===" << endl;
    cout << "Build: cmake -B build && cmake --build build" << endl;
    cout << "Run EKF:" << endl;
    cout << "  echo '{\"frames\":[{\"measurements\":[{\"az\":0.5,\"rng\":1000,\"el\":0.1,\"timestamp\":0}],\"measurements\":[{\"az\":0.5,\"rng\":1000,\"el\":0.1,\"timestamp\":10}]}]}' | ./build/radar_ekf_cli --ekf" << endl;
    cout << "Run JPDA:" << endl;
    cout << "  echo '{\"frames\":[{\"measurements\":[{\"az\":0.5,\"rng\":1000,\"el\":0.1,\"timestamp\":0}]}]}' | ./build/radar_ekf_cli --jpda --Pd 0.9" << endl;
    cout << "Run MHT:" << endl;
    cout << "  echo '{\"frames\":[{\"measurements\":[{\"az\":0.5,\"rng\":1000,\"el\":0.1,\"timestamp\":0}]}]}' | ./build/radar_ekf_cli --mht --min_hits 1" << endl;
    cout << endl;
}

// ============================================================================
// Main
// ============================================================================
int main() {
    cout << "radar-ekf Library Examples" << endl;
    cout << "==========================" << endl << endl;
    
    example_basic_ekf();
    example_imm_maneuvering();
    example_jpda_multi_target();
    example_mht_crossing();
    example_stress_50_targets();
    example_cli_usage();
    
    cout << "All examples completed!" << endl;
    return 0;
}