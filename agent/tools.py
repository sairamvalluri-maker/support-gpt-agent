
def check_order_status(order_id: str) -> str:
    # Demo behavior
    if order_id.startswith("A"):
        return f"Order {order_id} is in transit and expected in 2–3 business days."
    return f"Order {order_id} has been delivered."
