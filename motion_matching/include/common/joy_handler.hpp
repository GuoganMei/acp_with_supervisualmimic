#pragma once
// 手柄处理（scheduler 内部组件，每周期 update）：
//  · 键位注册：joy_source 名 → 组合键串（如 walk:"RB + B"），解析为按钮 index 集合；
//  · joy_source 生成：每周期据当前手柄电平，在「组合被精确按下」的那一刻锁存对应 joy_source 名
//    （≡ T 旧逻辑：按一下切模式/变体，锁存到下次切换；松手不回退）。
//  · 边沿/电平判别接口：按 index / 按钮名 / 按钮名组合查 当前电平 / 上升沿 / 下降沿，供外部逻辑复用。
//
// **精确匹配**（pressed/rising_edge/falling_edge 三者一致）：所查键集合须恰好等于当前按下集合
//  ——所查键全部按下且无任何其他键按下。故按下 LB+B 时查 "B" 或 "RB + B" 均返回 false。
//
// **边沿消费语义**（取自 T 基线 remote_controller.cpp 的 pending 锁存模型）：每周期 update 据
//  电平跳变把「release→press」记入 pending_press_、「press→release」记入 pending_release_；
//  rising_edge / falling_edge 查询**仅在返回 true 时消费**对应 pending（清位）。这样外部可异步、
//  非每周期地查询而不漏边沿（旧的 prev/cur 升降沿模型须每次 update 后立即查询才不漏）。
//  pressed 是纯电平查询，不消费。
//
// 按钮名→index 由 button_map 配置（A/T 手柄布局不同，须按机型配）；组合内出现未配置名则
// 该项注册失败/查询返回 false。本类只面对内部 JoyState{axes,buttons}（A HmiCommand / T Joy 已在
// cyber_interface 归一）。

#include <map>
#include <string>
#include <vector>

#include "common/data_type.hpp"

namespace tars::wbc
{

    class JoyHandler
    {
    public:
        JoyHandler() = default;
        ~JoyHandler() = default;

        // 按钮名→index 映射（组合串解析依赖；如 "RB"→5）。重复调用覆盖。
        void set_button_map(const std::map<std::string, int> &button_map);

        // 据手柄类型返回内置 button_map（按钮名→index）。当前内置 "XBox" 布局，将来按需扩展
        // 其它手柄类型；未知类型返回空表（由调用方告警）。手柄归一后下标在代码内固定，不进配置。
        static std::map<std::string, int> button_map_for(const std::string &joy_type);

        // 保留组合（如 traj_source 切换键 "LB + RB + X"）：禁止被注册为 joy_source。
        // register_source 遇到按钮集合与之相等的绑定则拒绝（告警跳过）。须在 register_sources 前设。
        void reserve_combo(const std::string &combo);

        // 键位注册：joy_source 名 → 组合键串（"RB + B" / "B"，'+' 分隔、忽略空白）。
        // 解析为按钮 index 集合；组合内有未在 button_map 的按钮名、或与保留组合相同则注册失败
        //（告警）返回 false。
        bool register_source(const std::string &name, const std::string &combo);
        // 批量注册（如来自 config.joy_bindings）；逐项调 register_source，失败项跳过。
        void register_sources(const std::map<std::string, std::string> &bindings);

        // 独立操作键，不改变 joy_source。应在注册选链键后设置。
        bool register_action(const std::string &name, const std::string &combo);
        bool action_pressed(const std::string &name) const;
        bool action_rising_edge(const std::string &name);

        // 每周期更新：吃当前 JoyState，刷新电平 + pending 边沿锁存，并在「joy_source 组合刚按下」
        // 时（精确匹配 + 消费该组合上升沿）锁存 joy_source。
        void update(const JoyState &joy);

        // 当前 joy_source（锁存的最近触发组合名；从未触发 = "none"）。
        const std::string &joy_source() const { return joy_source_; }

        // 复位锁存的 joy_source 为 "none"（scheduler 进 kReady 复位用）。不动电平/pending，
        // 故须重新按下组合（产生新的上升沿）才会再次锁存新源。
        void clear_joy_source() { joy_source_ = "none"; }

        // ── 电平查询（精确匹配，不消费）：所查键全部按下且无其他键按下 ──
        bool pressed(int button) const;
        bool pressed(const std::string &button_name) const;
        bool pressed(const std::vector<std::string> &button_names) const;

        // ── 上升沿查询（精确匹配，命中即消费）：当前恰为该集合按下，且集合内有未消费的
        //    release→press 边沿 → 返回 true 并消费该集合的 pending_press ──
        bool rising_edge(int button);
        bool rising_edge(const std::string &button_name);
        bool rising_edge(const std::vector<std::string> &button_names);

        // ── 下降沿查询（精确匹配，命中即消费）：当前无集合外按键按下，且集合内有未消费的
        //    press→release 边沿 → 返回 true 并消费该集合的 pending_release ──
        bool falling_edge(int button);
        bool falling_edge(const std::string &button_name);
        bool falling_edge(const std::vector<std::string> &button_names);

    private:
        struct Binding
        {
            std::string name;
            std::vector<int> buttons; // 组合按钮 index（精确匹配：恰好这些按下、无其他）
        };

        int button_index(const std::string &name) const; // 未知名返回 -1
        // 按钮名集合 → index 集合；任一未知名则返回 false（idx 内容无效）。
        bool resolve(const std::vector<std::string> &names, std::vector<int> &idx) const;

        // 当前按下集合是否恰好等于 idx（精确电平匹配，多按/少按任意键即 false）。
        bool pressed_exact(const std::vector<int> &idx) const;
        // 当前是否无 idx 之外的按键被按下（idx 内成员可部分释放）。下降沿精确匹配用。
        bool no_foreign_pressed(const std::vector<int> &idx) const;
        // 精确上升沿（命中消费 pending_press）。idx 越界/空 → false。
        bool consume_rising(const std::vector<int> &idx);
        // 精确下降沿（命中消费 pending_release）。idx 越界/空 → false。
        bool consume_falling(const std::vector<int> &idx);

        std::map<std::string, int> button_map_;
        bool xbox_button_layout_ = false;
        std::vector<int> reserved_combo_;   // 保留组合按钮 index（已排序；空=无）
        std::map<std::string, std::vector<int>> action_combos_;
        std::vector<Binding> bindings_;     // 注册顺序保留（精确匹配下至多一条命中）
        std::vector<int> levels_;           // 当前周期各按钮电平
        std::vector<bool> pending_press_;   // 未消费的 release→press 边沿（与 levels_ 同尺寸）
        std::vector<bool> pending_release_; // 未消费的 press→release 边沿（与 levels_ 同尺寸）
        std::string joy_source_ = "none";
    };

} // namespace tars::wbc
