from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.multioutput import MultiOutputRegressor


def models(seed, boost):
    yield "linear", LogisticRegression(max_iter=2000), Ridge(alpha=10)
    yield "svm", SVC(), SVR()
    kw = dict(n_estimators=500, max_depth=6, min_samples_leaf=2, random_state=seed, n_jobs=2)
    yield "rf", RandomForestClassifier(**kw, class_weight="balanced"), RandomForestRegressor(**kw)
    yield "extra", ExtraTreesClassifier(**kw, class_weight="balanced"), ExtraTreesRegressor(**kw)
    kw = dict(random_state=seed, hidden_layer_sizes=(64, 32), max_iter=2000)
    yield "mlp", MLPClassifier(**kw), MLPRegressor(**kw)
    if boost:
        from xgboost import XGBClassifier, XGBRegressor
        from lightgbm import LGBMClassifier, LGBMRegressor

        kw = dict(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            n_jobs=2,
            random_state=seed,
        )
        yield "xgb", XGBClassifier(**kw), XGBRegressor(**kw)
        kw.update(subsample_freq=1, verbosity=-1)
        yield "lgb", LGBMClassifier(**kw), LGBMRegressor(**kw)


def predict(pair, x, y, s, tr, te):
    clf, reg = pair
    a = x.reshape(len(x), -1)
    clf.fit(a[tr], s[tr])
    if isinstance(clf, SVC):
        from scipy.special import expit

        score = expit(clf.decision_function(a[te]))
    else:
        score = clf.predict_proba(a[te])[:, 1]
    pred = MultiOutputRegressor(reg).fit(a[tr], y[tr]).predict(a[te])
    return score, pred
