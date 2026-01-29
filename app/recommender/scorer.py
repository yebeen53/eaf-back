from app.model.predictor import predict

def find_best(candidates: list[dict]) -> tuple[dict, float]:
    """
    consume_rate 최소가 되는 후보 선택
    """
    best_setting = None
    best_value = float("inf")

    for c in candidates:
        y = predict(c)
        if y < best_value:
            best_value = y
            best_setting = c

    return best_setting, float(best_value)
