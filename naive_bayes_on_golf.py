#import stuffs idk
import pandas as pd

df = pd.read_csv("golfdata.csv")

Attributes = ["Outlook","Temperature","Humidity","Windy"]
def Nbayes(X):
    Nyes = (df["Play_Golf"] == "Yes").sum()
    Pyes = Nyes/ df.shape[0]
    Nno = (df["Play_Golf"] != "Yes").sum()
    Pno = Nno/ df.shape[0]
    Presultyes = 1
    Presultno = 1
    for o,i in zip(X,Attributes):
        total = (df[i] == o).sum()
        countyes = ((df[i] == o) & (df["Play_Golf"] == "Yes")).sum()/ Nyes
  
        Presultyes *= countyes
        countno = ((df[i] == o) & (df["Play_Golf"] != "Yes")).sum()/Nno

        Presultno*= countno
    Presultyes *= Pyes 
    Presultno *= Pno

    Presultyes = Presultyes/(Presultyes+Presultno)
    Presultno = Presultno/(Presultyes+Presultno)

    if (Presultyes>Presultno):
        print("You can Play Golfff")
    else:
        print("Fahhhhhhh")

today = ["Sunny", "Hot", "Normal", False]
Nbayes(today)
