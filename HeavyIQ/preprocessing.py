import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.preprocessing import OrdinalEncoder




TE = (
    'InventoryGroupCategory FunctionalClassification Spec_BaseClass '
    'Spec_SubClass Spec_ReleaseSeries Spec_VariantModifier RegionCode '
    'UtilizationTier CabinType DrivetrainType AssetScaleFactor '
    'DataOriginCode VendorPartnerID'
).split()


FE = 'Spec_FullDescriptor AssetID ProductConfigID'.split()
NUM = ['OperationalHoursMeter', 'equipment_age', 'usage_rate', 'log_hours']





class Preprocessor:
    def base(self, raw):
        x = raw.reindex(columns=self.raw_columns).copy()
        d = pd.to_datetime(x.pop('TransactionDate'), errors='coerce')

        for name in ['year', 'month', 'day', 'dayofweek', 'quarter']:
            x['sale_' + name] = getattr(d.dt, name)

        for c in self.numeric_raw:
            x[c] = pd.to_numeric(x[c], errors='coerce')

        x['equipment_age'] = (
            x.sale_year - x.ManufactureYear
        ).where(lambda s: s >= 0)
        h = x.OperationalHoursMeter.where(lambda s: s >= 0)
        x['usage_rate'] = h / (x.equipment_age + 1)
        x['log_hours'] = np.log1p(h)
        return x.replace([np.inf, -np.inf], np.nan)

    def prepare(self, raw):
        x = self.base(raw).drop(columns=self.empty)

        for c in self.sparse:
            x[c + '_present'] = x[c].notna().astype(int)

        x['spec_richness'] = x[
            [c + '_present' for c in self.sparse]
        ].sum(axis=1)

        for c in self.cats:
            x[c] = x[c].astype('string').fillna('Missing').astype(str)

        for c in self.medians:
            x[c + '_missing'] = x[c].isna().astype(int)
            x[c] = x[c].fillna(self.medians[c])

        return x

    def fit_transform(self, raw, y):
        self.raw_columns = [
            c for c in raw if c not in ['TransactionID', 'TargetValue']
        ]
        self.numeric_raw = (
            raw[self.raw_columns]
            .select_dtypes(include='number')
            .columns.tolist()
        )
        self.numeric_raw = [
            c for c in self.numeric_raw if c != 'TransactionDate'
        ]

        for c in ['ManufactureYear', 'OperationalHoursMeter']:
            if c not in self.numeric_raw:
                self.numeric_raw.append(c)

        b = self.base(raw)
        self.empty = [
            c
            for c in b
            if b[c].isna().mean() > .995 and c not in NUM
        ]
        b = b.drop(columns=self.empty)
        self.cats = [
            c
            for c in b
            if not pd.api.types.is_numeric_dtype(b[c])
        ]
        self.sparse = [
            c for c in self.cats if b[c].isna().mean() > .3
        ]
        self.medians = {
            c: float(b[c].median()) if b[c].notna().any() else 0.
            for c in NUM
        }

        x = self.prepare(raw)
        y = pd.Series(np.asarray(y), index=x.index)
        self.mean = float(y.mean())
        self.te = {}
        self.freq = {}

        for c in TE:
            if c not in x:
                continue

            def mapping(a, target):
                summary = target.groupby(a).agg(['sum', 'count'])
                return (
                    summary['sum'] + 10 * target.mean()
                ) / (summary['count'] + 10)

            self.te[c] = mapping(x[c], y)
            out = np.zeros(len(x))

            for train_index, validation_index in KFold(
                5,
                shuffle=True,
                random_state=42,
            ).split(x):
                fold_mapping = mapping(
                    x[c].iloc[train_index],
                    y.iloc[train_index],
                )
                out[validation_index] = (
                    x[c]
                    .iloc[validation_index]
                    .map(fold_mapping)
                    .fillna(y.iloc[train_index].mean())
                )

            x[c + '_te'] = out

        for c in FE:
            if c in x:
                self.freq[c] = x[c].value_counts()
                x[c + '_freq'] = x[c].map(self.freq[c])

        self.encoder = OrdinalEncoder(
            handle_unknown='use_encoded_value',
            unknown_value=-1,
        )
        if self.cats:
            x[self.cats] = self.encoder.fit_transform(x[self.cats])

        self.columns = x.columns.tolist()
        return x.astype(float)

    def transform(self, raw):
        x = self.prepare(raw)

        for c, mapping in self.te.items():
            x[c + '_te'] = x[c].map(mapping).fillna(self.mean)

        for c, mapping in self.freq.items():
            x[c + '_freq'] = x[c].map(mapping).fillna(0)

        if self.cats:
            x[self.cats] = self.encoder.transform(x[self.cats])

        return x[self.columns].astype(float)
