#include "controllers/t_motion_matching_joy/config.hpp"

#include <filesystem>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace tars::wbc::t_motion_matching_joy
{
namespace
{
namespace fs = std::filesystem;

std::string scalar_string(const YAML::Node &n, const std::string &key)
{
    if (!n || !n.IsScalar())
        throw std::runtime_error(std::string(kYamlFile) + ": " + key + " must be a string");
    const std::string s = n.as<std::string>();
    if (s.empty())
        throw std::runtime_error(std::string(kYamlFile) + ": " + key + " must not be empty");
    return s;
}

std::int64_t scalar_int(const YAML::Node &n, const std::string &key, std::int64_t minimum)
{
    if (!n || !n.IsScalar())
        throw std::runtime_error(std::string(kYamlFile) + ": " + key + " must be an integer");
    std::int64_t v = 0;
    try
    {
        v = n.as<std::int64_t>();
    }
    catch (const std::exception &)
    {
        throw std::runtime_error(std::string(kYamlFile) + ": " + key + " must be an integer");
    }
    if (v < minimum)
        throw std::runtime_error(std::string(kYamlFile) + ": " + key + " must be >= " + std::to_string(minimum));
    return v;
}
} // namespace

const char *input_joy_source_name(InputJoySource s)
{
    return s == InputJoySource::kPico ? "pico" : "pad";
}

const char *nav_arrival_name(NavArrival a)
{
    return a == NavArrival::kPass ? "pass" : "stop";
}

const char *log_capture_name(LogCapture c)
{
    return c == LogCapture::kNone ? "none" : c == LogCapture::kHash ? "hash" : "full";
}

V2Config parse_v2_config(const std::string &experiment_path)
{
    V2Config c;
    c.yaml_path = (fs::path(experiment_path) / kYamlFile).string();
    if (!fs::exists(c.yaml_path))
        throw std::runtime_error("file not found: " + c.yaml_path);
    YAML::Node root;
    try
    {
        root = YAML::LoadFile(c.yaml_path);
    }
    catch (const std::exception &e)
    {
        throw std::runtime_error(c.yaml_path + ": " + e.what());
    }
    if (!root.IsMap())
        throw std::runtime_error(c.yaml_path + ": top level must be a mapping");
    for (const char *k : {"runtime_package", "input_device_profile", "log"})
        if (!root[k])
            throw std::runtime_error(std::string(kYamlFile) + ": missing required key " + k);
    c.runtime_package = scalar_string(root["runtime_package"], "runtime_package");
    c.xpgmt_preview = root["xpgmt_preview"].as<bool>(false);
    if (root["pace_by_feedback_time"])
        c.pace_by_feedback_time = root["pace_by_feedback_time"].as<bool>();
    c.input_device_profile = scalar_string(root["input_device_profile"], "input_device_profile");
    const YAML::Node log = root["log"];
    if (!log.IsMap())
        throw std::runtime_error(std::string(kYamlFile) + ": log must be a mapping");
    if (!log["capture"])
        throw std::runtime_error(std::string(kYamlFile) + ": missing required key log.capture");
    const std::string capture = scalar_string(log["capture"], "log.capture");
    if (capture == "full")
        c.log_capture = LogCapture::kFull;
    else if (capture == "hash")
        c.log_capture = LogCapture::kHash;
    else if (capture == "none")
        c.log_capture = LogCapture::kNone;
    else
        throw std::runtime_error(std::string(kYamlFile) + ": log.capture must be full, hash or none");
    // A step log needs a directory, a capacity and a ring; capture none ignores them.
    if (c.log_capture != LogCapture::kNone)
    {
        for (const char *k : {"dir", "capacity_mb", "ring_rows"})
            if (!log[k])
                throw std::runtime_error(std::string(kYamlFile) + ": missing required key log." + k +
                                         " (log.capture is " + capture + ")");
        c.log_dir = scalar_string(log["dir"], "log.dir");
        c.log_capacity_mb = scalar_int(log["capacity_mb"], "log.capacity_mb", 64);
        c.log_ring_rows = scalar_int(log["ring_rows"], "log.ring_rows", 256);
        if (c.log_ring_rows > (1 << 20))
            throw std::runtime_error(std::string(kYamlFile) + ": log.ring_rows must be <= 1048576");
    }
    if (root["input_joy_source"])
    {
        const std::string s = scalar_string(root["input_joy_source"], "input_joy_source");
        if (s == "pad")
            c.input_joy_source = InputJoySource::kPad;
        else if (s == "pico")
            c.input_joy_source = InputJoySource::kPico;
        else
            throw std::runtime_error(std::string(kYamlFile) + ": input_joy_source must be pad or pico");
    }
    if (root["nav_intent"])
    {
        const YAML::Node n = root["nav_intent"];
        if (!n.IsMap())
            throw std::runtime_error(std::string(kYamlFile) + ": nav_intent must be a mapping");
        if (n["enabled"])
            c.nav_intent_enabled = n["enabled"].as<bool>();
        if (n["independent"])
            c.nav_independent = n["independent"].as<bool>();
        if (n["arrival"])
        {
            const std::string a = scalar_string(n["arrival"], "nav_intent.arrival");
            if (a == "stop")
                c.nav_arrival = NavArrival::kStop;
            else if (a == "pass")
                c.nav_arrival = NavArrival::kPass;
            else
                throw std::runtime_error(std::string(kYamlFile) + ": nav_intent.arrival must be stop or pass");
        }
        if (const YAML::Node o = n["v_override"])
        {
            if (o["enabled"])
                c.nav_v_override.enabled = o["enabled"].as<bool>();
            if (o["v"])
                c.nav_v_override.v = o["v"].as<double>();
        }
        if (const YAML::Node s = n["stop_threshold"])
        {
            if (s["position_m"])
                c.nav_stop_threshold.position_m = s["position_m"].as<double>();
            if (s["yaw_rad"])
                c.nav_stop_threshold.yaw_rad = s["yaw_rad"].as<double>();
        }
    }
    if (root["upper_override"])
    {
        const YAML::Node u = root["upper_override"];
        if (!u.IsMap())
            throw std::runtime_error(std::string(kYamlFile) + ": upper_override must be a mapping");
        UpperOverrideConfig &o = c.upper_override;
        const auto flag = [&](const char *k, bool &out) {
            if (!u[k])
                return;
            try
            {
                out = u[k].as<bool>();
            }
            catch (const std::exception &)
            {
                throw std::runtime_error(std::string(kYamlFile) + ": upper_override." + k + " must be a bool");
            }
        };
        const auto seconds = [&](const char *k, double &out) {
            if (!u[k])
                return;
            try
            {
                out = u[k].as<double>();
            }
            catch (const std::exception &)
            {
                throw std::runtime_error(std::string(kYamlFile) + ": upper_override." + k + " must be a number");
            }
            if (!(out >= 0.0))
                throw std::runtime_error(std::string(kYamlFile) + ": upper_override." + k + " must be >= 0");
        };
        flag("include_waist", o.include_waist);
        if (u["joint_keywords"])
        {
            if (!u["joint_keywords"].IsSequence())
                throw std::runtime_error(std::string(kYamlFile) + ": upper_override.joint_keywords must be a list");
            o.joint_keywords = u["joint_keywords"].as<std::vector<std::string>>();
        }
        seconds("blend_in_s", o.blend_in_s);
        seconds("blend_out_s", o.blend_out_s);
        seconds("stale_timeout_s", o.stale_timeout_s);
    }
    return c;
}

} // namespace tars::wbc::t_motion_matching_joy
