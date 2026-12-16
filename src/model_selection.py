def best_model(results, mode=None):
    return min((r for r in results if r['split']=='September' and (mode is None or r['mode']==mode)), key=lambda r:r['MAE'])
