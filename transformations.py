
import numpy as np
import pandas as pd
from scipy.stats import skew, ttest_ind, chi2_contingency
from sklearn.base import BaseEstimator, TransformerMixin
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.tools.tools import add_constant


def select_columns(X, variables):
    return X.loc[:, variables]



# ============================================================
# 1. FEATURE ENGINEERING
# ============================================================

class FeatureEngineering(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        vars_a_regrouper=None,
        vars_numeriques=None,
        threshold=0.03,
        other_label='Autres'
    ):
        self.vars_a_regrouper = vars_a_regrouper
        self.vars_numeriques = vars_numeriques
        self.threshold = threshold
        self.other_label = other_label

    def fit(self, X, y=None):

        # 1. Détection des variables catégorielles à regrouper
        vars_cat = (
            ['activ_princ_cm', 'regions', 'departements']
            if self.vars_a_regrouper is None
            else self.vars_a_regrouper
        )

        self.rare_categories_ = {}

        for col in vars_cat:
            if col in X.columns:
                freq = X[col].value_counts(
                    normalize=True,
                    dropna=True
                )

                self.rare_categories_[col] = freq[
                    freq < self.threshold
                ].index.tolist()

        # 2. Détection dynamique des variables numériques
        if self.vars_numeriques is None:
            vars_num = X.select_dtypes(
                include=np.number
            ).columns.tolist()
        else:
            vars_num = self.vars_numeriques

        # 3. Identification des variables à transformer par log1p
        self.cols_to_log_ = []

        for col in vars_num:

            if col not in X.columns:
                continue

            valeurs = pd.to_numeric(
                X[col],
                errors='coerce'
            ).dropna()

            # Exclure les variables constantes et binaires
            if len(valeurs) > 0 and valeurs.nunique() > 2:

                if (valeurs >= 0).all():

                    asymetrie = skew(valeurs)

                    if np.isfinite(asymetrie) and asymetrie > 1:
                        self.cols_to_log_.append(col)

        return self

    def transform(self, X):

        Xv = X.copy()

        # 1. Regroupement des modalités rares
        for col, modalites_rares in self.rare_categories_.items():

            if col in Xv.columns and len(modalites_rares) > 0:

                masque_rare = (
                    Xv[col].isin(modalites_rares)
                    & Xv[col].notna()
                )

                Xv.loc[masque_rare, col] = self.other_label

        # 2. Transformation logarithmique
        for col in self.cols_to_log_:

            if col in Xv.columns:

                num_vals = pd.to_numeric(
                    Xv[col],
                    errors='coerce'
                )

                Xv[col] = np.log1p(num_vals.clip(lower=0))

        return Xv



# ============================================================
# 2. WINSORIZATION
# ============================================================

class Winsorizor(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        Q1 = np.nanquantile(X, q=0.25, axis=0)
        Q3 = np.nanquantile(X, q=0.75, axis=0)

        IQR = Q3 - Q1
        self.lower_ = Q1 - 1.5 * IQR
        self.upper_ = Q3 + 1.5 * IQR

        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)

        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X_new = np.asarray(X, dtype=float).copy()
        return np.clip(X_new, a_min=self.lower_, a_max=self.upper_)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)

        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_

        return np.asarray(
            [f"x{i}" for i in range(self.n_features_in_)],
            dtype=object
        )



# ============================================================
# 3. SELECTION STATISTIQUE
# ============================================================

class StatisticalSelector(BaseEstimator, TransformerMixin):

    def __init__(
        self,
        target_threshold=0.05,
        vif_threshold=5,
        variables_a_conserver=None,
        variables_a_exclure=None
    ):
        self.target_threshold = target_threshold
        self.vif_threshold = vif_threshold
        self.variables_a_conserver = variables_a_conserver
        self.variables_a_exclure = variables_a_exclure

    def fit(self, X, y):

        X = X.copy()
        y = pd.Series(y, index=X.index)

        # 1. Exclusion des variables non admissibles
        if self.variables_a_exclure is not None:
            X = X.drop(
                columns=[
                    col for col in self.variables_a_exclure
                    if col in X.columns
                ]
            )

        variables_num = X.select_dtypes(
            include=np.number
        ).columns.tolist()

        variables_cat = X.select_dtypes(
            exclude=np.number
        ).columns.tolist()

        retenues = []

        # 2. Tests statistiques sur les variables numériques
        for col in variables_num:

            g1 = pd.to_numeric(
                X.loc[y == 1, col],
                errors='coerce'
            ).dropna()

            g0 = pd.to_numeric(
                X.loc[y == 0, col],
                errors='coerce'
            ).dropna()

            if len(g1) >= 2 and len(g0) >= 2:

                _, p = ttest_ind(
                    g1, g0,
                    equal_var=False
                )

                if np.isfinite(p) and p < self.target_threshold:
                    retenues.append(col)

        # 3. Tests du Chi-deux sur les variables catégorielles
        for col in variables_cat:

            tableau = pd.crosstab(X[col], y)

            if tableau.shape[0] >= 2 and tableau.shape[1] == 2:

                _, p, _, _ = chi2_contingency(tableau)

                if p < self.target_threshold:
                    retenues.append(col)

        # 4. Variables éventuellement conservées de force
        if self.variables_a_conserver is not None:

            for col in self.variables_a_conserver:

                if col in X.columns and col not in retenues:
                    retenues.append(col)

        # 5. Calcul du VIF sur les variables numériques retenues
        num_vif = [
            col for col in retenues
            if col in variables_num
            and X[col].nunique(dropna=True) > 1
        ]

        if len(num_vif) >= 2:

            X_vif = X[num_vif].apply(
                pd.to_numeric,
                errors='coerce'
            )

            X_vif = X_vif.replace(
                [np.inf, -np.inf],
                np.nan
            )

            X_vif = X_vif.dropna(axis=1, how='all')
            X_vif = X_vif.fillna(X_vif.median())

            while X_vif.shape[1] >= 2:

                X_const = add_constant(
                    X_vif,
                    has_constant='add'
                )

                vifs = pd.Series(
                    [
                        variance_inflation_factor(
                            X_const.values, i
                        )
                        for i in range(1, X_const.shape[1])
                    ],
                    index=X_vif.columns
                )

                if vifs.max() <= self.vif_threshold:
                    break

                a_supprimer = vifs.idxmax()

                if a_supprimer in retenues:
                    retenues.remove(a_supprimer)

                X_vif = X_vif.drop(
                    columns=[a_supprimer]
                )

        # 6. Enregistrement des variables finales
        self.variables_retenues_ = [
            col for col in X.columns
            if col in retenues
        ]

        return self

    def transform(self, X):

        return X.loc[
            :, self.variables_retenues_
        ].copy()
