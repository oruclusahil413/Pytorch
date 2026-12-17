import matplotlib.pyplot as plt
import seaborn as sns

def roasting(x,y):

    sns.scatterplot(x=x["temperature_c"],
                    y=y,
                    color="red",
                    alpha=0.8,)

    plt.show()