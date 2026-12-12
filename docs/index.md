# mlkit

Custom implementations of CS229 and classic machine learning algorithms from scratch.

## Quickstart

```python
import numpy as np
from mlkit.linear_model import LinearRegression  # replace with your actual module

x = np.array([[1.0], [2.0], [3.0]])
y = np.array([2.0, 4.0, 6.0])

model = LinearRegression().fit(x, y)
print(model.predict([[4.0]]))
```

Browse the **API Reference** tab to explore all estimators.