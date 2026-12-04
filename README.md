# radar-ekf

**C++20 radar tracking library** — EKF + IMM + JPDA + MHT for polar radar measurements (azimuth, range, elevation). Header-only, Eigen3 only dependency.

## What it does

Takes radar measurements in polar coordinates (azimuth, range, elevation) and produces Cartesian position/velocity estimates with covariance. Includes multi-model filtering (IMM) and multi-target tracking (JPDA, MHT).

## Quick Start (Complete Example)

```cpp
#include <radar_ekf/radar_ekf.hpp>
#include <iostream>

using namespace radar_ekf;

int main() {
    // 1. Configure filter
    RadarEKF::Config cfg;
    cfg.dt = 1.0;                          // 1 second update rate
    cfg.process_noise.q = 0.5;             // m²/s³ (maneuvering target)
    cfg.meas_noise.sigma_range = 50.0;     // 50m range noise
    cfg.meas_noise.sigma_azimuth = 0.5 * M_PI / 180.0;   // 0.5° azimuth noise
    cfg.meas_noise.sigma_elevation = 0.5 * M_PI / 180.0; // 0.5° elevation noise

    RadarEKF ekf(cfg);

    // 2. First measurement initializes the filter
    Measurement z;
    z << 0.5, 1000.0, 0.1;  // azimuth=0.5rad, range=1000m, elevation=0.1rad
    ekf.init(z, 0.0);

    // 3. Process subsequent frames
    for (int i = 1; i <= 10; ++i) {
        // Simulate measurement (in real code: read from radar)
        z << 0.5 + 0.01*i, 1000.0 + 10*i, 0.1;
        
        ekf.step(z, i * 1.0);  // predict + update
        
        // Access estimates
        Eigen::Vector3d pos = ekf.position();   // Cartesian position (m)
        Eigen::Vector3d vel = ekf.velocity();   // Cartesian velocity (m/s)
        Covariance P = ekf.covariance();        // 6x6 covariance
        
        std::cout << "t=" << i << " pos=(" << pos.x() << "," << pos.y() << "," << pos.z()
                  << ") vel=(" << vel.x() << "," << vel.y() << "," << vel.z() << ")\n";
    }
    return 0;
}
```

## Build

```bash
# Requires: CMake 3.16+, C++20 compiler, Eigen3
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Run tests
./build/radar_ekf_test              # Core EKF (8 tests)
./build/radar_ekf_test_extended     # IMM/JPDA/MHT (26 tests)
./build/radar_ekf_example           # Demo trajectory
```

## Install (Optional)

```bash
cmake --install build --prefix /usr/local
# In your CMakeLists.txt:
# find_package(radar_ekf REQUIRED)
# target_link_libraries(your_app PRIVATE radar_ekf::radar_ekf)
```

## Coordinate System

| Variable | Frame | Units | Range |
|----------|-------|-------|-------|
| `x, y, z` | Cartesian (ENU) | meters | - |
| `vx, vy, vz` | Cartesian velocity | m/s | - |
| `azimuth` | Angle from +X toward +Y | radians | `[-π, π]` |
| `range` | Radial distance | meters | `≥0` |
| `elevation` | Angle from XY plane toward +Z | radians | `[-π/2, π/2]` |

## Core EKF Configuration

```cpp
RadarEKF::Config cfg;
cfg.dt = 1.0;                           // Update interval (seconds)

cfg.process_noise.q = 0.5;              // Accel variance m²/s³ (0.1–2.0)

cfg.meas_noise.sigma_range = 50.0;      // Range noise (meters)
cfg.meas_noise.sigma_azimuth = 0.0087;  // Azimuth noise (radians) ~0.5°
cfg.meas_noise.sigma_elevation = 0.0087; // Elevation noise (radians) ~0.5°
```

**Typical radar values:**
- Range noise: 25–100 m
- Angle noise: 0.1–1.0° (0.0017–0.017 rad)
- Process noise q: 0.1 (constant vel) → 2.0 (high maneuver)

## Multi-Model IMM (Maneuvering Targets)

```cpp
#include <radar_ekf/imm.hpp>

IMMConfig cfg;
cfg.num_models = 3;  // CV, CA, CT
cfg.dt = 1.0;

// Model transition probabilities (row-stochastic)
cfg.markov_matrix = Eigen::MatrixXd(3,3);
cfg.markov_matrix << 
    0.90, 0.05, 0.05,
    0.05, 0.90, 0.05,
    0.05, 0.05, 0.90;

cfg.process_noise_q = {0.1, 1.0, 0.5};  // CV, CA, CT
cfg.initial_mu = {0.8, 0.1, 0.1};       // Start with CV most likely

IMMFilter imm(cfg);
imm.init(measurement, timestamp);
imm.step(new_measurement, new_timestamp);

// Access
auto mu = imm.modelProbabilities();  // [CV_prob, CA_prob, CT_prob]
auto model = imm.mostLikelyModel();  // MotionModel::CV/CA/CT
Eigen::Vector3d pos = imm.position();
```

**Models:**
- **CV** (6D): Constant velocity `[x,y,z,vx,vy,vz]`
- **CA** (9D): Constant acceleration `[x,y,z,vx,vy,vz,ax,ay,az]`
- **CT** (7D): Coordinated turn `[x,y,z,vx,vy,vz,ω]`

## JPDA Multi-Target Tracking

```cpp
#include <radar_ekf/jpda.hpp>

JPDAConfig cfg;
cfg.Pd = 0.9;                    // Detection probability
cfg.lambda_fa = 1e-6;            // False alarm density (per m³)
cfg.use_clustering = true;       // Enable clustering for performance
cfg.min_hits_for_confirm = 3;    // Frames before confirmed
cfg.max_coast_cycles = 5;        // Frames before deletion

JPDATracker jpda(cfg);

// Each frame: pass ALL measurements at once
std::vector<MeasurementData> meas;
meas.push_back({z1, timestamp, 0, true});  // sensor_id=0
meas.push_back({z2, timestamp, 0, true});
// ... add all measurements from all sensors

jpda.process(meas, timestamp);

// Get confirmed tracks
auto tracks = jpda.confirmedTracks();
for (const auto& t : tracks) {
    Eigen::Vector3d pos = t.ekf.position();
    Eigen::Vector3d vel = t.ekf.velocity();
    int id = t.id;
}
```

**Key parameters:**
- `Pd`: 0.7–0.99 (lower = more missed detections tolerated)
- `lambda_fa`: 1e-4–1e-8 (higher = more clutter expected)
- `use_clustering`: **Always true** for >5 targets (performance)

## MHT Multi-Target Tracking

```cpp
#include <radar_ekf/mht.hpp>

MHTConfig cfg;
cfg.max_hypotheses_per_track = 100;   // Cap per track
cfg.max_global_hypotheses = 500;      // Cap global
cfg.n_scan_pruning = 3;               // Prune after 3 scans
cfg.min_hits_for_confirm = 3;

MHTTracker mht(cfg);

mht.process(measurements, timestamp);

auto tracks = mht.confirmedTracks();
for (const auto& t : tracks) {
    Eigen::Vector3d pos = t.best_state.head<3>();
    double prob = t.best_prob;
}
```

**Key parameters:**
- `n_scan_pruning`: 2–5 (higher = more history, slower)
- `merge_threshold`: 0.9–0.999 (higher = more aggressive merging)
- `max_global_hypotheses`: 100–2000 (cap for real-time)

## Architecture

```
include/radar_ekf/
  radar_ekf.hpp   # Core EKF (header-only, ~400 lines)
  imm.hpp         # IMM filter (~700 lines)
  jpda.hpp        # JPDA tracker (~650 lines)
  mht.hpp         # MHT tracker (~800 lines)
src/radar_ekf.cpp  # Empty (reserved for future out-of-line)
tests/
  test.cpp            # Core EKF tests (8)
  test_extended.cpp   # IMM/JPDA/MHT tests (26)
examples/example.cpp  # Full trajectory demo
```

## Running Tests

```bash
./build/radar_ekf_test              # 8 core EKF tests
./build/radar_ekf_test_extended     # 26 IMM/JPDA/MHT tests
```

| Suite | Tests | Covers |
|-------|-------|--------|
| Core EKF | 8 | Jacobian FD, init, predict, update, cycle |
| IMM | 8 | Models, switching, mixed state, CT turn rate, CA accel |
| JPDA | 10 | Clustering, Pd<1, coalescence, ID continuity, exact/approx |
| MHT | 9 | N-scan, merging, prob sum, deletion, label continuity |
| Integration | 3 | IMM+JPDA, IMM+MHT, 50-target stress |

## Requirements

- C++20 compiler (GCC 10+, Clang 12+, MSVC 19.28+)
- CMake 3.16+
- Eigen 3.3+ (auto-downloaded via FetchContent if not system-installed)

## License

MIT