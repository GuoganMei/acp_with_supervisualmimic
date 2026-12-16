#include "common/joy_handler.hpp"

#include <algorithm>
#include <sstream>

#include "cyber/common/log.h"

namespace tars::wbc
{

    namespace
    {
        // 去首尾空白。
        std::string trim(const std::string &s)
        {
            const auto b = s.find_first_not_of(" \t");
            if (b == std::string::npos)
            {
                return "";
            }
            const auto e = s.find_last_not_of(" \t");
            return s.substr(b, e - b + 1);
        }

        // 组合键串（"RB + B"，'+' 分隔、忽略空白）→ 去重排序的按钮 index 集合。
        // 任一段未在 button_map（idx<0）则置 ok=false（内容仍含已解析项，调用方据 ok 处理）。
        std::vector<int> parse_combo(const std::string &combo,
                                     const std::map<std::string, int> &button_map, bool &ok)
        {
            ok = true;
            std::vector<int> buttons;
            std::stringstream ss(combo);
            std::string tok;
            while (std::getline(ss, tok, '+'))
            {
                const std::string key = trim(tok);
                if (key.empty())
                {
                    continue;
                }
                auto it = button_map.find(key);
                if (it == button_map.end())
                {
                    AWARN << "event=op_failed op=parse_combo combo=\"" << combo
                          << "\" unknown_button=" << key << " reason=button_not_in_map";
                    ok = false;
                    continue;
                }
                buttons.push_back(it->second);
            }
            std::sort(buttons.begin(), buttons.end());
            buttons.erase(std::unique(buttons.begin(), buttons.end()), buttons.end());
            return buttons;
        }
    } // namespace

    void JoyHandler::set_button_map(const std::map<std::string, int> &button_map)
    {
        button_map_ = button_map;
        xbox_button_layout_ = button_map_ == button_map_for("XBox");
    }

    std::map<std::string, int> JoyHandler::button_map_for(const std::string &joy_type)
    {
        if (joy_type == "XBox")
        {
            // 标准 Xbox 手柄 buttons 布局（Linux xpad / sensor_msgs.Joy）。
            //   LB/RB = 左/右肩键，BACK=View，START=Menu，GUIDE=Xbox 键，LS/RS=左/右摇杆按下。
            // 参考轴布局（axes，joy_axis_index 用）：0 左摇杆X、1 左摇杆Y、2 LT、3 右摇杆X、
            //   4 右摇杆Y、5 RT、6 DPad X、7 DPad Y。
            return {
                {"A", 0}, {"B", 1}, {"X", 2}, {"Y", 3},
                {"LB", 4}, {"RB", 5}, {"BACK", 6}, {"START", 7},
                {"GUIDE", 8}, {"LS", 9}, {"RS", 10}};
        }
        AWARN << "event=op_failed op=button_map_for joy_type=" << joy_type
              << " reason=unsupported_joy_type return=empty";
        return {};
    }

    int JoyHandler::button_index(const std::string &name) const
    {
        auto it = button_map_.find(name);
        return it == button_map_.end() ? -1 : it->second;
    }

    bool JoyHandler::resolve(const std::vector<std::string> &names, std::vector<int> &idx) const
    {
        idx.clear();
        for (const auto &name : names)
        {
            const int i = button_index(name);
            if (i < 0)
            {
                return false; // 未知名 → 整体失败
            }
            idx.push_back(i);
        }
        std::sort(idx.begin(), idx.end());
        idx.erase(std::unique(idx.begin(), idx.end()), idx.end());
        return !idx.empty();
    }

    void JoyHandler::reserve_combo(const std::string &combo)
    {
        bool ok = false;
        reserved_combo_ = parse_combo(combo, button_map_, ok);
        if (!ok)
        {
            AWARN << "event=op_failed op=reserve_combo combo=\"" << combo
                  << "\" reason=has_unknown_button return=partial";
        }
        else
        {
            AINFO << "event=joy_combo_reserved module=wbc combo=\"" << combo << "\"";
        }
    }

    bool JoyHandler::register_source(const std::string &name, const std::string &combo)
    {
        if (name.empty())
        {
            AWARN << "event=op_failed op=register_joy_source reason=empty_name return=false";
            return false;
        }
        bool ok = false;
        std::vector<int> buttons = parse_combo(combo, button_map_, ok);
        if (!ok || buttons.empty())
        {
            AWARN << "event=op_failed op=register_joy_source target=" << name
                  << " combo=\"" << combo << "\" reason=no_valid_button return=skip";
            return false;
        }
        // 与保留组合（如 traj_source 切换键）相同则拒绝：该键位禁止用于 joy_source。
        if (!reserved_combo_.empty() && buttons == reserved_combo_)
        {
            AWARN << "event=op_failed op=register_joy_source target=" << name
                  << " combo=\"" << combo << "\" reason=combo_reserved_for_traj_switch return=skip";
            return false;
        }

        // 同名覆盖（重复注册以最后一次为准）。
        for (auto &b : bindings_)
        {
            if (b.name == name)
            {
                b.buttons = std::move(buttons);
                return true;
            }
        }
        bindings_.push_back(Binding{name, std::move(buttons)});
        AINFO << "event=joy_source_registered module=wbc name=" << name
              << " combo=\"" << combo << "\"";
        return true;
    }

    void JoyHandler::register_sources(const std::map<std::string, std::string> &bindings)
    {
        for (const auto &[name, combo] : bindings)
        {
            register_source(name, combo);
        }
    }

    bool JoyHandler::register_action(const std::string &name, const std::string &combo)
    {
        bool ok = false;
        auto buttons = parse_combo(combo, button_map_, ok);
        if (!ok || buttons.size() < 2 || buttons == reserved_combo_ ||
            std::any_of(bindings_.begin(), bindings_.end(), [&](const Binding &binding) {
                return binding.buttons == buttons;
            }) || std::any_of(action_combos_.begin(), action_combos_.end(), [&](const auto &action) {
                return action.second == buttons;
            }))
            return false;

        return action_combos_.emplace(name, std::move(buttons)).second;
    }

    bool JoyHandler::action_pressed(const std::string &name) const
    {
        const auto action = action_combos_.find(name);
        return action != action_combos_.end() && pressed_exact(action->second);
    }

    bool JoyHandler::action_rising_edge(const std::string &name)
    {
        const auto action = action_combos_.find(name);
        return action != action_combos_.end() && consume_rising(action->second);
    }

    void JoyHandler::update(const JoyState &joy)
    {
        // Linux js forwards button indexes directly. Some Xbox devices omit
        // GUIDE, placing the two stick clicks at 8 and 9 instead of 9 and 10.
        const bool missing_guide = xbox_button_layout_ && joy.buttons.size() == 10;
        const std::size_t n = joy.buttons.size() + (missing_guide ? 1 : 0);
        if (levels_.size() != n)
        {
            // 首帧或按钮数变化：重置历史（pending 与 levels 同尺寸）。
            levels_.assign(n, 0);
            pending_press_.assign(n, false);
            pending_release_.assign(n, false);
        }
        // 据电平跳变记 pending（消费由 rising_edge/falling_edge 查询完成）。
        for (std::size_t i = 0; i < n; ++i)
        {
            const int now = missing_guide && i == 8 ? 0 : joy.buttons[i - (missing_guide && i > 8 ? 1 : 0)];
            const int was = levels_[i];
            if (now != 0 && was == 0)
            {
                pending_press_[i] = true;
            }
            else if (now == 0 && was != 0)
            {
                pending_release_[i] = true;
            }
            levels_[i] = now;
        }

        // joy_source 锁存：精确匹配下至多一条 binding 命中（命中即消费其上升沿）。
        for (const auto &b : bindings_)
        {
            if (consume_rising(b.buttons))
            {
                if (b.name != joy_source_)
                {
                    AINFO << "event=joy_source_triggered module=wbc from=" << joy_source_
                          << " to=" << b.name;
                    joy_source_ = b.name;
                }
                break;
            }
        }
    }

    bool JoyHandler::pressed_exact(const std::vector<int> &idx) const
    {
        if (idx.empty())
        {
            return false;
        }
        for (const int i : idx)
        {
            if (i < 0 || i >= static_cast<int>(levels_.size()) || levels_[i] == 0)
            {
                return false; // 集合内有键未按下/越界
            }
        }
        std::size_t pressed_total = 0;
        for (const int lvl : levels_)
        {
            if (lvl != 0)
            {
                ++pressed_total;
            }
        }
        return pressed_total == idx.size(); // 无集合外按键（idx 已去重）
    }

    bool JoyHandler::no_foreign_pressed(const std::vector<int> &idx) const
    {
        for (std::size_t i = 0; i < levels_.size(); ++i)
        {
            if (levels_[i] == 0)
            {
                continue;
            }
            if (std::find(idx.begin(), idx.end(), static_cast<int>(i)) == idx.end())
            {
                return false; // 有集合外按键被按下
            }
        }
        return true;
    }

    bool JoyHandler::consume_rising(const std::vector<int> &idx)
    {
        if (!pressed_exact(idx))
        {
            return false;
        }
        bool any = false;
        for (const int i : idx)
        {
            if (pending_press_[i]) // pressed_exact 已保证 i 在范围内
            {
                any = true;
                break;
            }
        }
        if (!any)
        {
            return false;
        }
        for (const int i : idx)
        {
            pending_press_[i] = false;
        }
        return true;
    }

    bool JoyHandler::consume_falling(const std::vector<int> &idx)
    {
        if (idx.empty() || !no_foreign_pressed(idx))
        {
            return false;
        }
        bool any = false;
        for (const int i : idx)
        {
            if (i < 0 || i >= static_cast<int>(pending_release_.size()))
            {
                return false;
            }
            if (pending_release_[i])
            {
                any = true;
            }
        }
        if (!any)
        {
            return false;
        }
        for (const int i : idx)
        {
            pending_release_[i] = false;
        }
        return true;
    }

    bool JoyHandler::pressed(int button) const
    {
        return pressed_exact(std::vector<int>{button});
    }

    bool JoyHandler::pressed(const std::string &button_name) const
    {
        return pressed(button_index(button_name));
    }

    bool JoyHandler::pressed(const std::vector<std::string> &button_names) const
    {
        std::vector<int> idx;
        return resolve(button_names, idx) && pressed_exact(idx);
    }

    bool JoyHandler::rising_edge(int button)
    {
        return consume_rising(std::vector<int>{button});
    }

    bool JoyHandler::rising_edge(const std::string &button_name)
    {
        return rising_edge(button_index(button_name));
    }

    bool JoyHandler::rising_edge(const std::vector<std::string> &button_names)
    {
        std::vector<int> idx;
        return resolve(button_names, idx) && consume_rising(idx);
    }

    bool JoyHandler::falling_edge(int button)
    {
        return consume_falling(std::vector<int>{button});
    }

    bool JoyHandler::falling_edge(const std::string &button_name)
    {
        return falling_edge(button_index(button_name));
    }

    bool JoyHandler::falling_edge(const std::vector<std::string> &button_names)
    {
        std::vector<int> idx;
        return resolve(button_names, idx) && consume_falling(idx);
    }

} // namespace tars::wbc
