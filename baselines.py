from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def families():
    yield "logistic", [(str(c), make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))) for c in (0.1, 1)]
    for name, cls in [("forest", RandomForestClassifier), ("extra_trees", ExtraTreesClassifier)]:
        yield name, [(str(leaf), cls(n_estimators=160, min_samples_leaf=leaf, random_state=417, n_jobs=2))
                     for leaf in (1, 3)]
    yield "hist_gb", [(str(n), HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=n,
                         early_stopping=False, random_state=417)) for n in (15, 31)]
