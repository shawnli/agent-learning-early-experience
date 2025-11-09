"""
TravelPlanner Environment Example with Self-Reflection

演示如何在TravelPlanner环境中使用自我反思
"""

import sys
sys.path.append('..')

from src.self_reflection import SelfReflection, create_sr_training_data
from src.environment import create_environment, Action


def main():
    """主函数"""
    print("=" * 60)
    print("TravelPlanner Environment - Self-Reflection Demo")
    print("=" * 60)
    print()
    
    # 1. 创建环境
    print("Step 1: Creating TravelPlanner environment...")
    env = create_environment("travel_planner", budget=1000, days=3)
    state = env.reset()
    print(f"Initial state: {state.description}\n")
    
    # 2. 创建自我反思模型
    print("Step 2: Creating Self-Reflection model...")
    sr = SelfReflection(model_name="gpt-4")
    print("Model created.\n")
    
    # 3. 准备训练数据
    print("Step 3: Preparing training data...")
    training_data = create_sr_training_data("travel_planner")
    print(f"Loaded {len(training_data['states'])} training examples.\n")
    
    # 4. 训练模型
    print("Step 4: Training the model...")
    sr.train(
        states=training_data["states"],
        expert_actions=training_data["expert_actions"],
        expert_results=training_data["expert_results"],
        suboptimal_actions=training_data["suboptimal_actions"],
        suboptimal_results=training_data["suboptimal_results"],
        epochs=3,
        batch_size=2
    )
    print()
    
    # 5. 测试反思生成
    print("Step 5: Testing reflection generation...")
    print("-" * 60)
    
    test_scenario = {
        "state": "Plan a 3-day trip to Tokyo with a budget of $1500.",
        "expert_action": "Book economy flight ($400) and mid-range hotel ($600)",
        "expert_result": "Within budget. $500 remaining for activities and food.",
        "suboptimal_action": "Book first-class flight ($1200) and luxury hotel ($800)",
        "suboptimal_result": "Exceeded budget by $500. Cannot afford activities."
    }
    
    print(f"\nScenario: {test_scenario['state']}\n")
    print("Option A (Suboptimal):")
    print(f"  Action: {test_scenario['suboptimal_action']}")
    print(f"  Result: {test_scenario['suboptimal_result']}\n")
    print("Option B (Expert):")
    print(f"  Action: {test_scenario['expert_action']}")
    print(f"  Result: {test_scenario['expert_result']}\n")
    
    reflection = sr.generate_reflection(
        test_scenario["state"],
        test_scenario["expert_action"],
        test_scenario["expert_result"],
        test_scenario["suboptimal_action"],
        test_scenario["suboptimal_result"]
    )
    
    print("Generated Reflection:")
    print(f"{reflection}")
    print("-" * 60)
    
    # 6. 测试动作选择
    print("\n\nStep 6: Testing action selection with reflection...")
    print("-" * 60)
    
    current_state = "You have $800 budget remaining. Need to book accommodation for 2 nights."
    candidate_actions = [
        "Book luxury hotel at $300/night (total $600)",
        "Book budget hotel at $80/night (total $160)",
        "Book mid-range hotel at $150/night (total $300)"
    ]
    
    print(f"\nCurrent Situation: {current_state}\n")
    print("Available Actions:")
    for i, action in enumerate(candidate_actions, 1):
        print(f"  {i}. {action}")
    
    # 基于之前的反思选择动作
    selected_action, reasoning = sr.select_action(
        current_state,
        reflection,
        candidate_actions
    )
    
    print(f"\nSelected Action: {selected_action}")
    print(f"Reasoning: {reasoning}")
    print("-" * 60)
    
    # 7. 在实际环境中测试
    print("\n\nStep 7: Testing in actual environment...")
    print("-" * 60)
    
    # 重置环境
    state = env.reset()
    print(f"Starting state: {state.description}\n")
    
    # 定义决策场景
    decision_scenarios = [
        {
            "description": "Booking flight",
            "expert": Action("book_flight", {"cost": 300, "type": "economy"}),
            "suboptimal": Action("book_flight", {"cost": 600, "type": "business"})
        },
        {
            "description": "Booking hotel",
            "expert": Action("book_hotel", {"cost": 150, "nights": 3}),
            "suboptimal": Action("book_hotel", {"cost": 300, "nights": 3})
        }
    ]
    
    for i, scenario in enumerate(decision_scenarios, 1):
        print(f"\nDecision {i}: {scenario['description']}")
        print(f"Current budget: ${env.remaining_budget}")
        
        # 模拟两种选择的结果
        print("\nOption A (Suboptimal):")
        print(f"  Action: {scenario['suboptimal'].name}")
        print(f"  Cost: ${scenario['suboptimal'].parameters['cost']}")
        print(f"  Remaining after: ${env.remaining_budget - scenario['suboptimal'].parameters['cost']}")
        
        print("\nOption B (Expert):")
        print(f"  Action: {scenario['expert'].name}")
        print(f"  Cost: ${scenario['expert'].parameters['cost']}")
        print(f"  Remaining after: ${env.remaining_budget - scenario['expert'].parameters['cost']}")
        
        # 生成反思
        reflection = sr.generate_reflection(
            f"Budget: ${env.remaining_budget}. Need to {scenario['description']}.",
            f"{scenario['expert'].name} for ${scenario['expert'].parameters['cost']}",
            f"Budget managed well. Enough for other expenses.",
            f"{scenario['suboptimal'].name} for ${scenario['suboptimal'].parameters['cost']}",
            f"Too expensive. May exceed budget."
        )
        
        print(f"\nReflection: {reflection}")
        
        # 执行专家动作
        next_state, reward, done = env.step(scenario['expert'])
        print(f"\nExecuted: {scenario['expert'].name}")
        print(f"Result: {next_state.description}")
        print(f"Reward: {reward}")
        
        if done:
            print("\nTrip planning completed!")
            break
        
        state = next_state
        print("-" * 60)
    
    # 8. 保存模型
    print("\n\nStep 8: Saving model...")
    model_path = "/tmp/travel_planner_sr_model.json"
    sr.save(model_path)
    print(f"Model saved to {model_path}")
    
    # 9. 显示最终结果
    print("\n\nStep 9: Final trip summary:")
    print("-" * 60)
    history = env.get_history()
    total_spent = 0
    
    for i, transition in enumerate(history, 1):
        cost = transition.action.parameters.get('cost', 0)
        total_spent += cost
        print(f"\nBooking {i}: {transition.action.name}")
        print(f"  Cost: ${cost}")
        print(f"  Details: {transition.action.parameters}")
    
    print(f"\nTotal spent: ${total_spent}")
    print(f"Remaining budget: ${env.remaining_budget}")
    print(f"Budget utilization: {(total_spent/env.budget)*100:.1f}%")
    
    if env.remaining_budget >= 0:
        print("\n✓ Trip planned successfully within budget!")
    else:
        print("\n✗ Budget exceeded!")
    
    print("\n" + "=" * 60)
    print("Demo completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
