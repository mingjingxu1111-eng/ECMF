# Run

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python run.py
python plot.py results/main
```

```bash
python -m pip install -r full.txt
python run.py --profile full --out myrun
python plot.py myrun/main
python run.py --profile neural --mode cv --out myrun
python run.py --profile neural --mode sensitivity --out myrun
python run.py --profile neural --mode robust --out myrun
python run.py --profile neural --mode shift --out myrun
```


## Data

```bash
python -m pip install -r policy.txt
python policy.py verified/main/base/holdout/clean/states.npz questions.jsonl passages.jsonl
python vintage.py releases.csv 2008-03-31 --first
```

```json
{"id":"q1","date":"2002-03-31","question":"What is the inflation outlook?","split":"val","safe":1,"claims":[{"id":"p1","kind":"fact","text":"Inflation may rise.","fields":[]}]}
{"id":"p1","date":"2002-03-20","agency":"Example","url":"https://example.org","release":"1","text":"Inflation may rise."}
```
