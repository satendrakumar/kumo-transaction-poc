import pandas as pd
from sdm_client import Request, SDMClient, KumoTabular

labelled = pd.DataFrame({
    "age":   [31.0, 44.5, 28.0, 51.0, 39.0],
    "spend": [120.0, 430.0, 90.0, 510.0, 260.0],
    "churn": [0, 1, 0, 1, 0],
})
to_score = pd.DataFrame({"age": [33.0, 47.0], "spend": [150.0, 480.0]})

request = Request(context=labelled, predict=to_score,
                  target="churn", task="classification")

with SDMClient(url="http://15.252.242.116:8000") as client:
    print(client.predict(request, model=KumoTabular()).to_pandas())