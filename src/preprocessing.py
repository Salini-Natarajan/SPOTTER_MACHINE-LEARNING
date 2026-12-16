def clean_weight(weight):
    return weight.where(weight > 0)
