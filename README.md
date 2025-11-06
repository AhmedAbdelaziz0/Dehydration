# Dehydration Detection

## Requirements

This code requires the following python packages

```
pip install scikit-learn torch numpy
```

## Example Usage:

Create an object with the model given
```python
msm = MultiSubjectModel("global_hydration_model.pkl")
```

Inference can with rmssd or sdnn and it returns the number of hours, where `label is the number of hours since last drink`
```python
p = msm.infer({
        "hr": np.random.randint(60, 100),
        "rmssd": np.random.randint(30, 100),
        "sdnn": None
    }, subject_id=3, label=3)
print("Pred:", p)
```

Or you can return the class by using threshold
```python
p = msm.infer({
        "hr": np.random.randint(60, 100),
        "rmssd": np.random.randint(30, 100),
        "sdnn": None
    }, subject_id=3, label=3, threshold=3)
print("Pred:", p)
```

## Fine-Tune
1. The model saves the values given to it, and the label, when those values reach high variance (preset to 2) it will retrain that subject model.

You can force fine-tune a subject by using `force_finetune=True`

```python
p = msm.infer({
        "hr": 80,
        "rmssd": 90,
        "sdnn": None
    }, subject_id=3, label=3, forece_finetune=True)
```

2. You can retrain the global model with the `retrain_global` function
```python
mse = msm.retrain_global("rmssd")
print("RMSSD retrained MSE:", mse)
```

the model is saved and updated for all subjects, after which all subject will be fine-tuned based on future data.
