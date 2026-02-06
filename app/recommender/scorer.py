from app.model.predictor import predict


def find_best(candidates: list[dict]) -> tuple[dict, float]:
    """
    Selects the candidate with the minimum wattage_tmp.
    """
    best_setting = None
    best_value = float("inf")

    for c in candidates:
        y = predict(c)
        value = y.get("wattage_tmp")
        if value is None:
            raise ValueError("wattage_tmp is missing from model predictions.")
        if value < best_value:
            best_value = value
            best_setting = c

    return best_setting, float(best_value)
