"""
WebShop Environment Example with Implicit World Modeling

演示如何在WebShop环境中使用隐式世界建模
"""

import sys
sys.path.append('..')

from src.iwm import ImplicitWorldModel, create_iwm_training_data
from src.environment import create_environment, Action


def main():
    """主函数"""
    print("=" * 60)
    print("WebShop Environment - Implicit World Modeling Demo")
    print("=" * 60)
    print()
    
    # 1. 创建环境
    print("Step 1: Creating WebShop environment...")
    env = create_environment("webshop")
    state = env.reset()
    print(f"Initial state: {state.description}\n")
    
    # 2. 创建IWM模型
    print("Step 2: Creating Implicit World Model...")
    iwm = ImplicitWorldModel(model_name="gpt-4")
    print("Model created.\n")
    
    # 3. 准备训练数据
    print("Step 3: Preparing training data...")
    training_data = create_iwm_training_data("webshop")
    print(f"Loaded {len(training_data['states'])} training examples.\n")
    
    # 4. 训练模型
    print("Step 4: Training the model...")
    iwm.train(
        states=training_data["states"],
        actions=training_data["actions"],
        next_states=training_data["next_states"],
        epochs=3,
        batch_size=2
    )
    print()
    
    # 5. 使用模型进行预测
    print("Step 5: Testing predictions...")
    print("-" * 60)
    
    test_scenarios = [
        {
            "state": "You are on the homepage of an online shopping website.",
            "action": "Search for 'laptop bag'"
        },
        {
            "state": "You see search results showing 3 laptop bags with different prices.",
            "action": "Click on 'Professional Laptop Bag - $35'"
        },
        {
            "state": "You are viewing the product page for 'Professional Laptop Bag'.",
            "action": "Click 'Add to Cart' button"
        }
    ]
    
    for i, scenario in enumerate(test_scenarios, 1):
        print(f"\nTest Scenario {i}:")
        print(f"Current State: {scenario['state']}")
        print(f"Action: {scenario['action']}")
        
        predicted_next_state = iwm.predict(
            scenario['state'],
            scenario['action']
        )
        print(f"Predicted Next State: {predicted_next_state}")
        print("-" * 60)
    
    # 6. 在实际环境中测试
    print("\n\nStep 6: Testing in actual environment...")
    print("-" * 60)
    
    # 重置环境
    state = env.reset()
    print(f"Starting state: {state.description}\n")
    
    # 执行一系列动作
    actions_to_test = [
        Action("search", {"query": "shoes"}),
        Action("add_to_cart", {"product": "Running Shoes"}),
        Action("checkout", {})
    ]
    
    for i, action in enumerate(actions_to_test, 1):
        print(f"\nAction {i}: {action.name}")
        if action.parameters:
            print(f"Parameters: {action.parameters}")
        
        # 使用IWM预测下一状态
        predicted = iwm.predict(state.description, f"{action.name} with {action.parameters}")
        print(f"IWM Prediction: {predicted}")
        
        # 实际执行动作
        next_state, reward, done = env.step(action)
        print(f"Actual Result: {next_state.description}")
        
        if done:
            print("\nTask completed!")
            break
        
        state = next_state
    
    # 7. 保存模型
    print("\n\nStep 7: Saving model...")
    model_path = "/tmp/webshop_iwm_model.json"
    iwm.save(model_path)
    print(f"Model saved to {model_path}")
    
    # 8. 显示交互历史
    print("\n\nStep 8: Interaction history:")
    print("-" * 60)
    history = env.get_history()
    for i, transition in enumerate(history, 1):
        print(f"\nTransition {i}:")
        print(f"  State: {transition.state.description}")
        print(f"  Action: {transition.action.name}")
        print(f"  Next State: {transition.next_state.description}")
    
    print("\n" + "=" * 60)
    print("Demo completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
