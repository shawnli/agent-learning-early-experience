"""
Environment Interface for Agent Learning

定义智能体交互环境的通用接口
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class State:
    """环境状态"""
    description: str
    features: Dict[str, Any]
    is_terminal: bool = False


@dataclass
class Action:
    """智能体动作"""
    name: str
    parameters: Dict[str, Any]


@dataclass
class Transition:
    """状态转移"""
    state: State
    action: Action
    next_state: State
    reward: Optional[float] = None
    done: bool = False


class Environment(ABC):
    """
    环境基类
    
    定义智能体与环境交互的标准接口
    """
    
    def __init__(self, name: str):
        """
        初始化环境
        
        Args:
            name: 环境名称
        """
        self.name = name
        self.current_state = None
        self.history = []
    
    @abstractmethod
    def reset(self) -> State:
        """
        重置环境到初始状态
        
        Returns:
            初始状态
        """
        pass
    
    @abstractmethod
    def step(self, action: Action) -> Tuple[State, Optional[float], bool]:
        """
        执行动作，获取下一状态
        
        Args:
            action: 要执行的动作
            
        Returns:
            (next_state, reward, done)
        """
        pass
    
    @abstractmethod
    def get_available_actions(self, state: State) -> List[Action]:
        """
        获取当前状态下的可用动作
        
        Args:
            state: 当前状态
            
        Returns:
            可用动作列表
        """
        pass
    
    def record_transition(self, state: State, action: Action, 
                         next_state: State, reward: Optional[float] = None):
        """
        记录状态转移
        
        Args:
            state: 当前状态
            action: 执行的动作
            next_state: 下一状态
            reward: 奖励（可选）
        """
        transition = Transition(
            state=state,
            action=action,
            next_state=next_state,
            reward=reward,
            done=next_state.is_terminal
        )
        self.history.append(transition)
    
    def get_history(self) -> List[Transition]:
        """
        获取交互历史
        
        Returns:
            状态转移列表
        """
        return self.history
    
    def clear_history(self):
        """清空交互历史"""
        self.history = []


class WebShopEnvironment(Environment):
    """
    WebShop环境实现
    
    模拟在线购物网站的交互
    """
    
    def __init__(self):
        super().__init__("WebShop")
        self.products = [
            {"name": "Red Cotton Shirt", "price": 25, "category": "clothing"},
            {"name": "Blue Jeans", "price": 40, "category": "clothing"},
            {"name": "Running Shoes", "price": 60, "category": "shoes"},
            {"name": "Laptop Bag", "price": 35, "category": "accessories"},
        ]
        self.cart = []
        self.current_page = "homepage"
        self.search_results = []
    
    def reset(self) -> State:
        """重置到主页"""
        self.cart = []
        self.current_page = "homepage"
        self.search_results = []
        
        state = State(
            description="You are on the homepage of an online shopping website. You see a search bar and product categories.",
            features={
                "page": "homepage",
                "cart_items": 0,
                "available_actions": ["search", "browse_category"]
            }
        )
        self.current_state = state
        return state
    
    def step(self, action: Action) -> Tuple[State, Optional[float], bool]:
        """执行动作"""
        if action.name == "search":
            query = action.parameters.get("query", "")
            self.search_results = [
                p for p in self.products 
                if query.lower() in p["name"].lower()
            ]
            self.current_page = "search_results"
            
            next_state = State(
                description=f"You searched for '{query}'. Found {len(self.search_results)} products.",
                features={
                    "page": "search_results",
                    "results": self.search_results,
                    "cart_items": len(self.cart)
                }
            )
            
        elif action.name == "add_to_cart":
            product_name = action.parameters.get("product", "")
            product = next((p for p in self.products if p["name"] == product_name), None)
            
            if product:
                self.cart.append(product)
                next_state = State(
                    description=f"Added '{product_name}' to cart. Cart now has {len(self.cart)} items.",
                    features={
                        "page": self.current_page,
                        "cart_items": len(self.cart),
                        "cart": self.cart
                    }
                )
            else:
                next_state = self.current_state
                
        elif action.name == "checkout":
            total = sum(p["price"] for p in self.cart)
            next_state = State(
                description=f"Checkout completed. Total: ${total}. Thank you for shopping!",
                features={
                    "page": "checkout_complete",
                    "total": total,
                    "items": self.cart
                },
                is_terminal=True
            )
        else:
            next_state = self.current_state
        
        # 记录转移
        self.record_transition(self.current_state, action, next_state)
        self.current_state = next_state
        
        # WebShop通常没有明确的奖励信号
        reward = None
        done = next_state.is_terminal
        
        return next_state, reward, done
    
    def get_available_actions(self, state: State) -> List[Action]:
        """获取可用动作"""
        page = state.features.get("page", "homepage")
        
        if page == "homepage":
            return [
                Action("search", {"query": ""}),
                Action("browse_category", {"category": ""})
            ]
        elif page == "search_results":
            actions = [Action("add_to_cart", {"product": p["name"]}) 
                      for p in self.search_results]
            if self.cart:
                actions.append(Action("checkout", {}))
            return actions
        else:
            return []


class TravelPlannerEnvironment(Environment):
    """
    TravelPlanner环境实现
    
    模拟旅行规划任务
    """
    
    def __init__(self, budget: float = 1000, days: int = 3):
        super().__init__("TravelPlanner")
        self.budget = budget
        self.days = days
        self.remaining_budget = budget
        self.bookings = []
        self.current_day = 0
    
    def reset(self) -> State:
        """重置规划"""
        self.remaining_budget = self.budget
        self.bookings = []
        self.current_day = 0
        
        state = State(
            description=f"Plan a {self.days}-day trip with a budget of ${self.budget}.",
            features={
                "budget": self.budget,
                "remaining_budget": self.remaining_budget,
                "days": self.days,
                "bookings": []
            }
        )
        self.current_state = state
        return state
    
    def step(self, action: Action) -> Tuple[State, Optional[float], bool]:
        """执行动作"""
        cost = action.parameters.get("cost", 0)
        
        if cost > self.remaining_budget:
            # 超出预算
            next_state = State(
                description=f"Cannot complete action. Cost ${cost} exceeds remaining budget ${self.remaining_budget}.",
                features={
                    "remaining_budget": self.remaining_budget,
                    "bookings": self.bookings,
                    "error": "budget_exceeded"
                }
            )
            reward = -1.0  # 负奖励
        else:
            # 成功预订
            self.remaining_budget -= cost
            self.bookings.append({
                "action": action.name,
                "cost": cost,
                "details": action.parameters
            })
            
            done = len(self.bookings) >= 3  # 假设需要3个预订完成
            
            next_state = State(
                description=f"Booked {action.name} for ${cost}. Remaining budget: ${self.remaining_budget}.",
                features={
                    "remaining_budget": self.remaining_budget,
                    "bookings": self.bookings,
                    "completed": done
                },
                is_terminal=done
            )
            
            # 如果在预算内完成，给予奖励
            reward = 1.0 if done and self.remaining_budget >= 0 else 0.0
        
        self.record_transition(self.current_state, action, next_state, reward)
        self.current_state = next_state
        
        return next_state, reward, next_state.is_terminal
    
    def get_available_actions(self, state: State) -> List[Action]:
        """获取可用动作"""
        # 简化的动作空间
        return [
            Action("book_flight", {"cost": 300, "type": "economy"}),
            Action("book_flight", {"cost": 600, "type": "business"}),
            Action("book_hotel", {"cost": 150, "nights": 3}),
            Action("book_hotel", {"cost": 300, "nights": 3}),
            Action("book_activity", {"cost": 50, "type": "tour"}),
        ]


def create_environment(env_name: str, **kwargs) -> Environment:
    """
    工厂函数：创建环境实例
    
    Args:
        env_name: 环境名称
        **kwargs: 环境参数
        
    Returns:
        环境实例
    """
    if env_name == "webshop":
        return WebShopEnvironment()
    elif env_name == "travel_planner":
        return TravelPlannerEnvironment(**kwargs)
    else:
        raise ValueError(f"Unknown environment: {env_name}")


if __name__ == "__main__":
    # 测试WebShop环境
    print("=== Testing WebShop Environment ===\n")
    env = create_environment("webshop")
    
    state = env.reset()
    print(f"Initial State: {state.description}\n")
    
    # 搜索产品
    action = Action("search", {"query": "shirt"})
    next_state, reward, done = env.step(action)
    print(f"After search: {next_state.description}\n")
    
    # 添加到购物车
    action = Action("add_to_cart", {"product": "Red Cotton Shirt"})
    next_state, reward, done = env.step(action)
    print(f"After add to cart: {next_state.description}\n")
    
    # 结账
    action = Action("checkout", {})
    next_state, reward, done = env.step(action)
    print(f"After checkout: {next_state.description}")
    print(f"Done: {done}\n")
    
    # 测试TravelPlanner环境
    print("\n=== Testing TravelPlanner Environment ===\n")
    env = create_environment("travel_planner", budget=1000, days=3)
    
    state = env.reset()
    print(f"Initial State: {state.description}\n")
    
    # 预订航班
    action = Action("book_flight", {"cost": 300, "type": "economy"})
    next_state, reward, done = env.step(action)
    print(f"After booking flight: {next_state.description}")
    print(f"Reward: {reward}\n")
