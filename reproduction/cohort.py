"""Shared dataset inclusion rule for every empirical paper analysis."""
import pandas as pd
MIN_CLASS = 50
POPULATIONS = ('nocoword_survivors',)

def eligibility_table(populations):
    p = populations[populations.population.isin(POPULATIONS)]
    wide = p.pivot(index='dataset', columns='population', values=['io','control'])
    result = pd.DataFrame(index=wide.index)
    for pop in POPULATIONS:
        for label in ('io','control'):
            result[pop+'_'+label] = wide[(label,pop)]
        result[pop+'_eligible'] = (wide[('io',pop)] >= MIN_CLASS) & (wide[('control',pop)] >= MIN_CLASS)
    result['included'] = result[[p+'_eligible' for p in POPULATIONS]].all(axis=1)
    labels = {'nocoword_survivors': 'three-indicator'}
    result['exclusion_reason'] = [
        '; '.join(f'{labels[pop]} {label} < {MIN_CLASS}'
                  for pop in POPULATIONS for label in ('io','control')
                  if row[pop+'_'+label] < MIN_CLASS)
        for _, row in result.iterrows()]
    return result.reset_index()
