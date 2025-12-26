def thresold_median(y):
    threshold = y.median()
    y_col = (y > threshold).astype(int)
    return y_col