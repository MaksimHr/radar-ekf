#include <radar_ekf/radar_ekf.hpp>
#include <radar_ekf/jpda.hpp>
#include <radar_ekf/mht.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <iomanip>
#include <nlohmann/json.hpp>

using namespace radar_ekf;
using json = nlohmann::json;

// Convert JSON measurement to MeasurementData
MeasurementData jsonToMeasurement(const json& j) {
    MeasurementData md;
    md.z << j.at("az").get<double>(), j.at("rng").get<double>(), j.at("el").get<double>();
    md.timestamp = j.at("timestamp").get<double>();
    md.sensor_id = j.value("sensor_id", 0);
    md.validated = j.value("validated", true);
    return md;
}

// Convert track to JSON
json trackToJson(const JPDATrack& track) {
    json j;
    j["id"] = track.id;
    j["pos"] = {track.ekf.position().x(), track.ekf.position().y(), track.ekf.position().z()};
    j["vel"] = {track.ekf.velocity().x(), track.ekf.velocity().y(), track.ekf.velocity().z()};
    j["hit_count"] = track.hit_count;
    j["coast_cycles"] = track.coast_cycles;
    j["initialized"] = track.initialized;
    return j;
}

json trackToJson(const MHTTrack& track) {
    json j;
    j["id"] = track.id;
    j["pos"] = {track.best_state.x(), track.best_state.y(), track.best_state.z()};
    j["vel"] = {track.best_state.z(), track.best_state.y(), track.best_state.z()};
    j["hit_count"] = track.hit_count;
    j["coast_cycles"] = track.coast_cycles;
    j["confirmed"] = track.confirmed;
    j["prob"] = track.best_prob;
    return j;
}

json trackToJson(const RadarEKF& ekf) {
    json j;
    j["pos"] = {ekf.position().x(), ekf.position().y(), ekf.position().z()};
    j["vel"] = {ekf.velocity().x(), ekf.velocity().y(), ekf.velocity().z()};
    j["cov"] = json::array();
    for (int i = 0; i < 6; ++i) {
        json row = json::array();
        for (int j2 = 0; j2 < 6; ++j2) {
            row.push_back(ekf.covariance()(i, j2));
        }
        j["cov"].push_back(row);
    }
    return j;
}

int main(int argc, char* argv[]) {
    // Parse command line
    std::string mode = "jpda";  // default: jpda
    JPDAConfig jpda_cfg;
    MHTConfig mht_cfg;
    RadarEKF::Config ekf_cfg;
    
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--mht") {
            mode = "mht";
        } else if (arg == "--jpda") {
            mode = "jpda";
        } else if (arg == "--ekf") {
            mode = "ekf";
        } else if (arg == "--Pd" && i+1 < argc) {
            jpda_cfg.Pd = std::stod(argv[++i]);
            mht_cfg.Pd = jpda_cfg.Pd;
        } else if (arg == "--lambda_fa" && i+1 < argc) {
            jpda_cfg.lambda_fa = std::stod(argv[++i]);
            mht_cfg.lambda_fa = jpda_cfg.lambda_fa;
        } else if (arg == "--clustering") {
            jpda_cfg.use_clustering = true;
        } else if (arg == "--min_hits" && i+1 < argc) {
            jpda_cfg.min_hits_for_confirm = std::stoi(argv[++i]);
            mht_cfg.min_hits_for_confirm = jpda_cfg.min_hits_for_confirm;
        } else if (arg == "--max_coast" && i+1 < argc) {
            jpda_cfg.max_coast_cycles = std::stoi(argv[++i]);
            mht_cfg.max_coast_cycles = jpda_cfg.max_coast_cycles;
        } else if (arg == "--n_scan" && i+1 < argc) {
            mht_cfg.n_scan_pruning = std::stod(argv[++i]);
        } else if (arg == "--merge_thresh" && i+1 < argc) {
            mht_cfg.merge_threshold = std::stod(argv[++i]);
        }
    }

    // Read JSON from stdin
    std::string input;
    std::string line;
    while (std::getline(std::cin, line)) {
        input += line;
    }

    if (input.empty()) {
        std::cerr << "No input received" << std::endl;
        return 1;
    }

    json input_json;
    try {
        input_json = json::parse(input);
    } catch (const json::parse_error& e) {
        std::cerr << "JSON parse error: " << e.what() << std::endl;
        return 1;
    }

    // Parse measurements
    std::vector<std::vector<MeasurementData>> all_frames;
    
    if (input_json.is_array()) {
        // Array of frames
        for (const auto& frame : input_json) {
            std::vector<MeasurementData> frame_meas;
            for (const auto& m : frame.at("measurements")) {
                frame_meas.push_back(jsonToMeasurement(m));
            }
            all_frames.push_back(frame_meas);
        }
    } else if (input_json.is_object() && input_json.contains("frames")) {
        // Object with "frames" key
        for (const auto& frame : input_json.at("frames")) {
            std::vector<MeasurementData> frame_meas;
            for (const auto& m : frame.at("measurements")) {
                frame_meas.push_back(jsonToMeasurement(m));
            }
            all_frames.push_back(frame_meas);
        }
    } else {
        std::cerr << "Invalid input format: expected array of frames or object with 'frames' key" << std::endl;
        return 1;
    }

    // Run tracker
    json output;
    output["frames"] = json::array();
    
    if (mode == "mht") {
        MHTTracker mht(mht_cfg);
        
        for (const auto& frame : all_frames) {
            double timestamp = frame.empty() ? 0.0 : frame[0].timestamp;
            mht.process(frame, timestamp);
            
            auto tracks = mht.confirmedTracks();
            json frame_out;
            frame_out["timestamp"] = frame.empty() ? 0.0 : frame[0].timestamp;
            frame_out["tracks"] = json::array();
            for (const auto& t : tracks) {
                frame_out["tracks"].push_back(trackToJson(t));
            }
            output["frames"].push_back(frame_out);
        }
        output["mode"] = "MHT";
    } else if (mode == "ekf") {
        // Pure EKF mode - single target tracking
        RadarEKF ekf(ekf_cfg);
        bool ekf_initialized = false;
        
        for (const auto& frame : all_frames) {
            double timestamp = frame.empty() ? 0.0 : frame[0].timestamp;
            
            // For EKF mode, use first measurement only (single target)
            if (!frame.empty()) {
                if (!ekf_initialized) {
                    ekf.init(frame[0].z, timestamp);
                    ekf_initialized = true;
                } else {
                    ekf.predict(timestamp);
                    ekf.update(frame[0].z);
                }
            }
            
            json frame_out;
            frame_out["timestamp"] = frame.empty() ? 0.0 : frame[0].timestamp;
            frame_out["tracks"] = json::array();
            if (ekf.isInitialized()) {
                frame_out["tracks"].push_back(trackToJson(ekf));
            }
            output["frames"].push_back(frame_out);
        }
        output["mode"] = "EKF";
    } else {
        JPDATracker jpda(jpda_cfg);
        
        for (const auto& frame : all_frames) {
            double timestamp = frame.empty() ? 0.0 : frame[0].timestamp;
            jpda.process(frame, timestamp);
            
            auto tracks = jpda.confirmedTracks();
            json frame_out;
            frame_out["timestamp"] = frame.empty() ? 0.0 : frame[0].timestamp;
            frame_out["tracks"] = json::array();
            for (const auto& t : tracks) {
                frame_out["tracks"].push_back(trackToJson(t));
            }
            output["frames"].push_back(frame_out);
        }
        output["mode"] = "JPDA";
    }

    std::cout << output.dump(2) << std::endl;
    return 0;
}