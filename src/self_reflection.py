"""
Self-Reflection (SR) Implementation

自我反思：让模型学会解释"为什么专家动作比我的尝试更好"
"""

from typing import List, Dict, Tuple, Optional
import json


class SelfReflection:
    """
    自我反思模型
    
    核心功能：
    1. 比较专家动作和次优动作的结果
    2. 生成自然语言推理，解释专家动作的优势
    3. 同时学习生成反思和选择正确动作
    """
    
    def __init__(self, model_name: str = "gpt-4", temperature: float = 0.7):
        """
        初始化自我反思模型
        
        Args:
            model_name: 使用的语言模型名称
            temperature: 生成温度参数
        """
        self.model_name = model_name
        self.temperature = temperature
        self.training_data = []
        
    def create_reflection_prompt(
        self,
        state: str,
        expert_action: str,
        expert_result: str,
        suboptimal_action: str,
        suboptimal_result: str
    ) -> str:
        """
        创建用于生成反思的提示
        
        Args:
            state: 当前状态描述
            expert_action: 专家选择的动作
            expert_result: 专家动作的结果
            suboptimal_action: 次优动作
            suboptimal_result: 次优动作的结果
            
        Returns:
            格式化的提示文本
        """
        prompt = f"""You are an intelligent agent learning to make better decisions by reflecting on different action outcomes.

Current Situation:
{state}

Two possible actions were considered:

Action A (Suboptimal): {suboptimal_action}
Result of Action A: {suboptimal_result}

Action B (Expert): {expert_action}
Result of Action B: {expert_result}

Please provide a detailed reflection that:
1. Analyzes the situation and the goal
2. Compares the outcomes of both actions
3. Explains why Action B (Expert) is better than Action A
4. Justifies the expert action based on the expected outcome
5. Highlights any constraints or requirements that the expert action satisfies

Your reflection should demonstrate step-by-step reasoning about why the expert action is more suitable.

Reflection:"""
        
        return prompt
    
    def generate_reflection(
        self,
        state: str,
        expert_action: str,
        expert_result: str,
        suboptimal_action: str,
        suboptimal_result: str
    ) -> str:
        """
        生成自我反思
        
        Args:
            state: 当前状态
            expert_action: 专家动作
            expert_result: 专家动作结果
            suboptimal_action: 次优动作
            suboptimal_result: 次优动作结果
            
        Returns:
            生成的反思文本
        """
        prompt = self.create_reflection_prompt(
            state, expert_action, expert_result,
            suboptimal_action, suboptimal_result
        )
        
        reflection = self._call_language_model(prompt)
        return reflection
    
    def create_action_selection_prompt(
        self,
        state: str,
        reflection: str,
        candidate_actions: List[str]
    ) -> str:
        """
        创建用于选择动作的提示（结合反思）
        
        Args:
            state: 当前状态
            reflection: 之前的反思
            candidate_actions: 候选动作列表
            
        Returns:
            格式化的提示文本
        """
        actions_text = "\n".join([f"{i+1}. {action}" for i, action in enumerate(candidate_actions)])
        
        prompt = f"""You are an intelligent agent that learns from reflection.

Current Situation:
{state}

Previous Reflection:
{reflection}

Available Actions:
{actions_text}

Based on the current situation and your previous reflection, select the best action.
Explain your reasoning briefly and then state your choice.

Response:"""
        
        return prompt
    
    def select_action(
        self,
        state: str,
        reflection: str,
        candidate_actions: List[str]
    ) -> Tuple[str, str]:
        """
        基于反思选择动作
        
        Args:
            state: 当前状态
            reflection: 反思内容
            candidate_actions: 候选动作列表
            
        Returns:
            (选择的动作, 推理过程)
        """
        prompt = self.create_action_selection_prompt(state, reflection, candidate_actions)
        response = self._call_language_model(prompt)
        
        # 解析响应，提取选择的动作
        # 实际实现中需要更复杂的解析逻辑
        selected_action = candidate_actions[0]  # 占位符
        reasoning = response
        
        return selected_action, reasoning
    
    def _call_language_model(self, prompt: str) -> str:
        """
        调用语言模型生成文本
        
        Args:
            prompt: 输入提示
            
        Returns:
            模型生成的文本
        """
        # 实际实现中应该调用OpenAI API或其他LLM API
        return "[Generated reflection/response would be here]"
    
    def add_training_example(
        self,
        state: str,
        expert_action: str,
        expert_result: str,
        suboptimal_action: str,
        suboptimal_result: str,
        reflection: Optional[str] = None
    ):
        """
        添加训练样本
        
        Args:
            state: 当前状态
            expert_action: 专家动作
            expert_result: 专家结果
            suboptimal_action: 次优动作
            suboptimal_result: 次优结果
            reflection: 可选的反思文本
        """
        self.training_data.append({
            "state": state,
            "expert_action": expert_action,
            "expert_result": expert_result,
            "suboptimal_action": suboptimal_action,
            "suboptimal_result": suboptimal_result,
            "reflection": reflection
        })
    
    def train(
        self,
        states: List[str],
        expert_actions: List[str],
        expert_results: List[str],
        suboptimal_actions: List[str],
        suboptimal_results: List[str],
        epochs: int = 3,
        batch_size: int = 4
    ):
        """
        训练自我反思模型
        
        Args:
            states: 状态列表
            expert_actions: 专家动作列表
            expert_results: 专家结果列表
            suboptimal_actions: 次优动作列表
            suboptimal_results: 次优结果列表
            epochs: 训练轮数
            batch_size: 批次大小
        """
        print(f"Training Self-Reflection Model with {len(states)} examples...")
        
        # 准备训练数据
        for state, exp_act, exp_res, sub_act, sub_res in zip(
            states, expert_actions, expert_results, 
            suboptimal_actions, suboptimal_results
        ):
            self.add_training_example(state, exp_act, exp_res, sub_act, sub_res)
        
        # 训练过程
        for epoch in range(epochs):
            print(f"Epoch {epoch + 1}/{epochs}")
            
            # 实际训练逻辑：
            # 1. 生成反思
            # 2. 预测专家动作
            # 3. 计算损失（反思质量 + 动作选择准确性）
            # 4. 更新模型参数
            
            total_loss = self._simulate_training_epoch(batch_size)
            print(f"  Loss: {total_loss:.4f}")
        
        print("Training completed!")
    
    def _simulate_training_epoch(self, batch_size: int) -> float:
        """
        模拟一个训练周期
        
        Args:
            batch_size: 批次大小
            
        Returns:
            平均损失
        """
        import random
        return random.uniform(0.1, 1.0)
    
    def evaluate(
        self,
        test_states: List[str],
        test_expert_actions: List[str],
        test_expert_results: List[str],
        test_suboptimal_actions: List[str],
        test_suboptimal_results: List[str]
    ) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            test_states: 测试状态列表
            test_expert_actions: 测试专家动作列表
            test_expert_results: 测试专家结果列表
            test_suboptimal_actions: 测试次优动作列表
            test_suboptimal_results: 测试次优结果列表
            
        Returns:
            评估指标字典
        """
        print(f"Evaluating on {len(test_states)} test examples...")
        
        correct_actions = 0
        total_examples = len(test_states)
        reflection_quality_scores = []
        
        for state, exp_act, exp_res, sub_act, sub_res in zip(
            test_states, test_expert_actions, test_expert_results,
            test_suboptimal_actions, test_suboptimal_results
        ):
            # 生成反思
            reflection = self.generate_reflection(state, exp_act, exp_res, sub_act, sub_res)
            
            # 选择动作
            selected_action, _ = self.select_action(
                state, reflection, [exp_act, sub_act]
            )
            
            # 检查是否选择了专家动作
            if selected_action == exp_act:
                correct_actions += 1
            
            # 评估反思质量（简化版本）
            quality_score = self._evaluate_reflection_quality(reflection)
            reflection_quality_scores.append(quality_score)
        
        action_accuracy = correct_actions / total_examples
        avg_reflection_quality = sum(reflection_quality_scores) / len(reflection_quality_scores)
        
        return {
            "action_accuracy": action_accuracy,
            "reflection_quality": avg_reflection_quality,
            "total_examples": total_examples,
            "correct_actions": correct_actions
        }
    
    def _evaluate_reflection_quality(self, reflection: str) -> float:
        """
        评估反思质量
        
        Args:
            reflection: 反思文本
            
        Returns:
            质量分数（0-1）
        """
        # 简化的质量评估
        # 实际应该使用更复杂的指标，如：
        # - 是否包含关键推理步骤
        # - 是否正确识别约束条件
        # - 逻辑连贯性等
        import random
        return random.uniform(0.6, 1.0)
    
    def save(self, filepath: str):
        """
        保存模型和训练数据
        
        Args:
            filepath: 保存路径
        """
        data = {
            "model_name": self.model_name,
            "temperature": self.temperature,
            "training_data": self.training_data
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """
        加载模型和训练数据
        
        Args:
            filepath: 加载路径
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.model_name = data["model_name"]
        self.temperature = data["temperature"]
        self.training_data = data["training_data"]
        
        print(f"Model loaded from {filepath}")


def create_sr_training_data(environment_name: str) -> Dict[str, List]:
    """
    为特定环境创建自我反思训练数据
    
    Args:
        environment_name: 环境名称（如 'travel_planner', 'science_world'）
        
    Returns:
        包含训练数据的字典
    """
    if environment_name == "travel_planner":
        # TravelPlanner环境示例数据
        states = [
            "Plan a 3-day trip to Paris with a budget of $1000. You need accommodation and transportation.",
            "You have $500 left after booking flights. You need to book a hotel for 3 nights.",
            "Day 1 in Paris. You want to visit the Eiffel Tower and have lunch nearby."
        ]
        
        expert_actions = [
            "Book a budget airline ticket for $300 and a 3-star hotel for $450",
            "Book a hotel in the city center for $150/night (total $450)",
            "Visit Eiffel Tower in the morning ($20 ticket) and have lunch at a local café ($15)"
        ]
        
        expert_results = [
            "Successfully booked flight and hotel within budget. $250 remaining for activities.",
            "Hotel booked successfully. Close to major attractions. $50 remaining in budget.",
            "Enjoyed the Eiffel Tower visit and lunch. Spent $35. $15 remaining."
        ]
        
        suboptimal_actions = [
            "Book a premium airline ticket for $600 and a luxury hotel for $800",
            "Book a hotel outside the city for $80/night (total $240)",
            "Take a taxi to Eiffel Tower ($30) and have lunch at an expensive restaurant ($50)"
        ]
        
        suboptimal_results = [
            "Exceeded budget by $400. Cannot afford activities.",
            "Hotel is far from attractions. Need to spend extra on transportation daily.",
            "Exceeded daily budget. Spent $80 instead of planned $35."
        ]
        
    elif environment_name == "science_world":
        # ScienceWorld环境示例数据
        states = [
            "You need to measure the pH of a solution. Available: pH paper, beaker, solution.",
            "The pH paper shows a reading of 3. You need to neutralize the solution.",
            "You have added sodium bicarbonate. The solution is now pH 7."
        ]
        
        expert_actions = [
            "Dip pH paper into the solution and compare with color chart",
            "Add small amounts of sodium bicarbonate gradually while testing pH",
            "Record the final pH and the amount of base used"
        ]
        
        expert_results = [
            "pH paper shows the solution is acidic (pH 3)",
            "Solution gradually becomes neutral. pH is now 7.",
            "Successfully recorded: Final pH = 7, Base used = 5ml"
        ]
        
        suboptimal_actions = [
            "Pour the solution directly onto the pH paper without proper procedure",
            "Add a large amount of sodium bicarbonate all at once",
            "Stop without recording measurements"
        ]
        
        suboptimal_results = [
            "pH paper is contaminated. Reading is unclear.",
            "Solution becomes too basic (pH 10). Overshot the target.",
            "No data recorded. Cannot analyze the experiment results."
        ]
    else:
        raise ValueError(f"Unknown environment: {environment_name}")
    
    return {
        "states": states,
        "expert_actions": expert_actions,
        "expert_results": expert_results,
        "suboptimal_actions": suboptimal_actions,
        "suboptimal_results": suboptimal_results
    }


if __name__ == "__main__":
    # 示例使用
    print("=== Self-Reflection Demo ===\n")
    
    # 创建模型
    sr = SelfReflection(model_name="gpt-4")
    
    # 准备训练数据
    training_data = create_sr_training_data("travel_planner")
    
    # 训练模型
    sr.train(
        states=training_data["states"],
        expert_actions=training_data["expert_actions"],
        expert_results=training_data["expert_results"],
        suboptimal_actions=training_data["suboptimal_actions"],
        suboptimal_results=training_data["suboptimal_results"],
        epochs=3
    )
    
    # 测试反思生成
    print("\n=== Testing Reflection Generation ===")
    test_state = "Plan a 2-day trip to London with a budget of $800."
    test_expert_action = "Book economy flight ($250) and budget hotel ($200)"
    test_expert_result = "Within budget. $350 remaining for activities."
    test_suboptimal_action = "Book business class flight ($500) and luxury hotel ($400)"
    test_suboptimal_result = "Exceeded budget by $100."
    
    reflection = sr.generate_reflection(
        test_state, test_expert_action, test_expert_result,
        test_suboptimal_action, test_suboptimal_result
    )
    
    print(f"\nState: {test_state}")
    print(f"\nExpert Action: {test_expert_action}")
    print(f"Expert Result: {test_expert_result}")
    print(f"\nSuboptimal Action: {test_suboptimal_action}")
    print(f"Suboptimal Result: {test_suboptimal_result}")
    print(f"\nGenerated Reflection: {reflection}")
    
    # 保存模型
    sr.save("/tmp/sr_model.json")
