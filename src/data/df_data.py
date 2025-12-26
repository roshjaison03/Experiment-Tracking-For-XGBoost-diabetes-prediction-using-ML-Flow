import pandas as pd

class DiabetesData():
    def __init__(self, bunch):
        self.data = bunch

    def show(self):
        return self.data

    def drop_column(self, *cols):
        self.data = self.data.drop(columns=list(cols), errors="ignore")
        return self.data
    
    def data_x_target_y(self,data,target_col):
        self.target = data[target_col]
        self.data = self.data.drop(columns=[target_col], errors="ignore",axis=1)
        return self.data, self.target

def cvt_to_df(bunch):
    df = pd.DataFrame(bunch.data, columns=bunch.feature_names)
    return df