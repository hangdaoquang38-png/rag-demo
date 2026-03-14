from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Item(BaseModel):
    name: str
    price: float = 0.0

@app.get("/")
def root():
    return {"status": "ok"}

@app.get("/hello/{name}")
def hello(name: str):
    return {"message": f"你好, {name}"}

@app.post("/items/")
def create_item(item: Item):
    return {"received_name": item.name, "received_price": item.price}