def split_data(d, month):
    if month == 'September':
        return d[d.date < '2025-09-01'], d[(d.date >= '2025-09-01') & (d.date < '2025-10-01')]
    if month == 'October':
        return d[d.date < '2025-10-01'], d[d.date >= '2025-10-01']
    raise ValueError(month)
