from langchain.chat_models import init_chat_model
from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command
from pydantic import Field, BaseModel


memory = MemorySaver()
load_dotenv()

class TransactionExtraction(BaseModel):
  category: str = Field(description="Категорія транзакції (наприклад, їжа, транспорт)")
  amount: float = Field(description="Сума транзакції")
  trip_id: str | None = Field(
      default=None, description="Ідентифікатор поїздки, якщо він згадується"
  )

class Investigation(BaseModel):
  service_mistake: bool = Field(description="чи це провина сервісу")
  system_error: bool = Field(description="чи була помилка системи")
  amount: float = Field(description="Сума транзакції")
  compensation : str | None = Field(
      default=None, description="яка компенсація відповідає випадку"
  )

class State(TypedDict):
    messages: Annotated[list, add_messages]
    trip_id: str
    user_id: str
    amount:float
    payWay: str
    category: Literal["financial_dispute", "security_issue", "service_complaints"]
    service_mistake:bool
    system_error: bool
    compensation: str
    trip_history: str
    reglament_rules: str
    resolution: str

llm = init_chat_model("openai:gpt-4o", temperature=0)

def get_trip_history(state: State) -> dict:
    '''Return the data from the companies docs
    :param qwestion: qwestion to doc
    :return: list of chuncks and docks
    '''
    return {"trip_history":
              {
                "trip_id": "tr_983142",
                "user_id": "usr_55412",
                "driver_id": "drv_883",
                "created_at": "2026-07-24T18:30:00Z",
                "status": "cancelled_by_driver",
                "route": {
                  "from": "Khreshchatyk St, 22",
                  "to": "Kyiv International Airport (Zhuliany)"
                },
                "fare": {
                  "amount": 50.00,
                  "currency": "UAH",
                  "payment_status": "charged_and_pending_refund",
                  "charged_amount": 50.00
                },
                "cancellation_reason": "Driver did not arrive at the pickup point",
                "support_tickets": [
                  {
                    "ticket_id": "tkt_1102",
                    "issue": "Списало гроші за скаховану поїздку",
                    "status": "open"
                  }
                ]
              }
    }

def get_reglament_rules(state: State) -> dict:
    '''Return the data from the companies docs
    :param qwestion: qwestion to doc
    :return: list of chuncks and docks
    '''
    return { "reglament_rules" : "Регламент №4.2: У разі скасування поїздки водієм після списання коштів з картки пасажира та за відсутності руху автомобіля до точки подачі протягом 10 хвилин, кошти підлягають повному поверненню на баланс або картку протягом 3 банківських днів. Правила компенсації: Якщо сума списання менше 500 UAH, рішення про автоматичне повернення приймається системою без додаткового погодження з оператором рівня L2."}


def classifier(state: State) -> State:
    structured_llm = llm.with_structured_output(TransactionExtraction)
    result = structured_llm.invoke(state["messages"])
    return {"amount": result.amount,
            "category": result.category,
            "trip_id":  result.trip_id
            }


def investigation(state: State) -> State:
    structured_llm = llm.with_structured_output(Investigation)
    result = structured_llm.invoke(state["messages"])
    return {"service_mistake": result.service_mistake,
            "system_error": result.system_error,
            "compensation":  result.compensation,
            "amount":result.amount
            }

def choose_conversion(state: State) -> str:
    if (state["amount"] < 100):
        return"small"
    else:
        return "big"

def auto_credit(state: State) -> dict:
    print("auto credit")
    return {"resolution": "credited automatically"}

def operator_pay(state: State) -> dict:
    decision = interrupt(f"Approve buying  stocks for ")

    if decision == "yes":
        print(" credit")
        return {"resolution": "credited"}
    else:
        print("no credit")
        return {"resolution": "crediting declined"}



builder = StateGraph(State)

builder.add_node(classifier)
builder.add_node( get_trip_history)
builder.add_node( get_reglament_rules)
builder.add_node(investigation)
builder.add_node(auto_credit)
builder.add_node(operator_pay)

builder.add_edge(START, "classifier")
builder.add_edge("classifier", "get_trip_history")
builder.add_edge("classifier", "get_reglament_rules")
builder.add_edge("get_trip_history", "investigation")
builder.add_edge("get_reglament_rules", "investigation")
builder.add_conditional_edges(
    "investigation",
    choose_conversion,
    {
        "small": "auto_credit",
        "big": "operator_pay",
    }
)
builder.add_edge("auto_credit", END)
builder.add_edge("operator_pay", END)
graph = builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "incident-1"}}

state = graph.invoke(
    {"messages": [{"role": "user", "content": """Добридень!

З мого рахунку було безпідставно списано кошти за поїздку, яка відбулася 14.07.2026 о 18:30 (маршрут: з вул. Хрещатик, 15 до пр-т Перемоги, 42).

Спірна сума: 50 грн.

Деталі проблеми:

Спосіб оплати: Apple Pay (картка *4821).

Суть питання: Поїздка була скасована за ініціативою водія через 5 хвилин після замовлення, оскільки він не зміг приїхати на точку подачі, проте з мого рахунку все одно відбулося списання коштів за скасування.

Прошу перевірити деталі цієї поїздки, розібратися у ситуації та повернути кошти на мій рахунок.

Заздалегідь дякую за допомогу!

З повагою,

Олена Коваленко

+380 (98) 123-45-67"""}]}, config
)

if "__interrupt__" in state:
    print("Пауза: требуется решение оператора ->", state["__interrupt__"])
    decision = input("Approve? (yes/no): ")
    state = graph.invoke(Command(resume=decision), config)

print("Категорія:", state.get("category"))
print("Сума:", state.get("amount"))
print("Компенсація:", state.get("compensation"))
print("Резолюція:", state.get("resolution"))
'''png_data = graph.get_graph().draw_mermaid_png()

with open("graph.png", "wb") as f:
    f.write(png_data)

print("Граф успешно сохранен в файл graph.png!")
'''