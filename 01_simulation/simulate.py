import argparse
import shutil
from contextlib import closing
import sqlite3
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
HOURS = 8760
MODELS = ROOT / 'models'
TARGETS = ['H_open_comfort_h', 'I_total_load_kWh_m2']
FIELDS = [f'Topen_{side}_{month:02d}_C' for month in range(4, 12) for side in ('L', 'U')]


class SQL:
    def __init__(self, path, variables):
        names = {name.casefold() for name in variables}
        with closing(sqlite3.connect(path)) as db:
            self.times = np.asarray(db.execute(
                'SELECT t.TimeIndex,t.Month,t.Day,t.Hour,t.Minute,t.Interval FROM Time t '
                'JOIN EnvironmentPeriods e ON e.EnvironmentPeriodIndex=t.EnvironmentPeriodIndex '
                'WHERE t.IntervalType=1 AND COALESCE(t.WarmupFlag,0)=0 AND e.EnvironmentType=3 '
                'ORDER BY t.TimeIndex').fetchall(), dtype=np.int64)
            if self.times.shape != (HOURS, 6) or not np.all(self.times[:, 5] == 60):
                raise ValueError('Expected one complete 8760-hour weather run')
            dictionary = db.execute(
                'SELECT ReportDataDictionaryIndex,KeyValue,Name,Units FROM ReportDataDictionary '
                "WHERE lower(ReportingFrequency)='hourly'").fetchall()
            self.dictionary = {}
            for idx, key, name, unit in dictionary:
                if name.casefold() in names:
                    pair = (name.casefold(), key.casefold())
                    if pair in self.dictionary:
                        raise ValueError('Duplicate hourly output: ' + str(pair))
                    self.dictionary[pair] = (int(idx), unit)
            ids = np.asarray(sorted(idx for idx, _ in self.dictionary.values()), dtype=np.int64)
            if not len(ids):
                raise ValueError('Required hourly outputs are missing')
            self.values = np.full((len(ids), HOURS), np.nan)
            cursor = db.execute(
                'SELECT r.ReportDataDictionaryIndex,r.TimeIndex,r.Value FROM ReportData r '
                'JOIN Time t ON t.TimeIndex=r.TimeIndex JOIN EnvironmentPeriods e '
                'ON e.EnvironmentPeriodIndex=t.EnvironmentPeriodIndex '
                'WHERE r.ReportDataDictionaryIndex IN (' + ','.join('?' for _ in ids) + ') '
                'AND t.IntervalType=1 AND COALESCE(t.WarmupFlag,0)=0 AND e.EnvironmentType=3', ids.tolist())
            while True:
                batch = cursor.fetchmany(200000)
                if not batch:
                    break
                values = np.asarray(batch, dtype=np.float64)
                di = np.searchsorted(ids, values[:, 0].astype(np.int64))
                ti = np.searchsorted(self.times[:, 0], values[:, 1].astype(np.int64))
                if np.any(ti >= HOURS) or not np.array_equal(self.times[ti, 0], values[:, 1].astype(np.int64)):
                    raise ValueError('Unexpected hourly timestamp')
                if np.isfinite(self.values[di, ti]).any():
                    raise ValueError('Duplicate hourly values')
                self.values[di, ti] = values[:, 2]
            if not np.isfinite(self.values).all():
                raise ValueError('Incomplete hourly outputs')
            self.indices = {int(value): index for index, value in enumerate(ids)}

    def get(self, name, key=None, unit=None):
        pairs = [(idx, actual_unit) for (variable, actual_key), (idx, actual_unit) in self.dictionary.items()
                 if variable == name.casefold() and (key is None or actual_key == key.casefold())]
        if len(pairs) != 1:
            raise ValueError('Missing or ambiguous hourly output: ' + name + '/' + str(key))
        idx, actual_unit = pairs[0]
        if unit is not None and actual_unit.casefold() != unit.casefold():
            raise ValueError('Unexpected output unit: ' + name)
        return self.values[self.indices[idx]]


def run_model(mode, sample, engine, directory, replay=None):
    directory.mkdir()
    text = (MODELS / f'{mode}.idf').read_text(encoding='ascii')
    for month in range(4, 12):
        text = text.replace(f'__LOW_{month:02d}__', format(float(sample[f'Topen_L_{month:02d}_C']), '.15g'))
        text = text.replace(f'__HIGH_{month:02d}__', format(float(sample[f'Topen_U_{month:02d}_C']), '.15g'))
    if '__LOW_' in text or '__HIGH_' in text:
        raise ValueError('Unresolved threshold placeholder')
    shutil.copyfile(MODELS / 'schedules.csv', directory / 'schedules.csv')
    if replay is not None:
        shutil.copy2(replay, directory / 'replay.csv')
    shutil.copy2(MODELS / 'weather.epw', directory / 'weather.epw')
    (directory / 'runtime.idf').write_text(text, encoding='utf-8')
    print(f'{mode}: simulation started', flush=True)
    with (directory / 'console.log').open('w', encoding='utf-8') as log:
        result = subprocess.run([str(engine), '-w', 'weather.epw', '-d', '.', 'runtime.idf'], cwd=directory,
                                stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    end = directory / 'eplusout.end'
    if result.returncode or not end.exists() or 'EnergyPlus Completed Successfully' not in end.read_text(errors='replace'):
        tail = (directory / 'console.log').read_text(errors='replace')[-1000:]
        raise RuntimeError(f'{mode}: {tail}')


def simulate(sample, engine, runtime):
    x = sample[FIELDS].to_numpy(float).reshape(8, 2)
    if not np.isfinite(x).all() or np.any(x[:, 0] > x[:, 1]):
        raise ValueError('Invalid monthly thresholds')
    rooms = pd.read_csv(MODELS / 'rooms.csv', float_precision='round_trip')
    controlled = rooms.zone.tolist()
    weather = pd.read_csv(MODELS / 'weather.epw', skiprows=8, header=None, float_precision='round_trip')
    work = pd.read_csv(MODELS / 'schedules.csv', usecols=['work_window']).work_window.to_numpy()
    index = 'Phase41 Native Hour Index'
    commands = ['Phase41 Native Command ' + z for z in controlled]
    run_model('free', sample, engine, runtime / 'free')
    names = ['Zone Mean Air Temperature', 'Zone Mean Radiant Temperature', index] + commands
    free = SQL(runtime / 'free' / 'eplusout.sql', names)
    if not np.array_equal(weather[[1, 2, 3]].to_numpy(dtype=np.int64), free.times[:, [1, 2, 3]]):
        raise ValueError('Weather and simulation calendars differ')
    if not np.allclose(free.get(index), np.arange(1, HOURS + 1), rtol=0, atol=1e-9):
        raise ValueError('EMS hour counter differs from replay order')
    month = weather[1].to_numpy(dtype=np.int64)
    outdoor = weather[6].to_numpy(dtype=np.float64)
    means = {m: float(outdoor[month == m].mean()) for m in range(1, 13)}
    lower = np.asarray([0.31 * means[int(m)] + 14.3 for m in month])
    upper = np.asarray([0.31 * means[int(m)] + 21.3 for m in month])
    eligible = np.isin(month, np.arange(4, 12)) & work.astype(bool)
    command = np.stack([free.get(name) for name in commands])
    if not np.allclose(command, np.round(command), rtol=0, atol=1e-9) or not np.isin(np.round(command), [0, 1]).all():
        raise ValueError('Free-model window commands are not binary')
    opened = np.round(command).astype(bool)
    if np.any(opened & ~eligible):
        raise ValueError('Free-model window opened outside the evaluation window')
    air = np.stack([free.get('Zone Mean Air Temperature', zone, 'C') for zone in controlled])
    radiant = np.stack([free.get('Zone Mean Radiant Temperature', zone, 'C') for zone in controlled])
    operative = 0.5 * (air + radiant)
    comfortable = opened & eligible & (operative >= lower) & (operative <= upper)
    replay = runtime / 'replay.csv'
    frame = pd.DataFrame(comfortable.T.astype(int), columns=controlled, index=np.arange(1, HOURS + 1))
    frame.to_csv(replay, index_label='hour_index', encoding='utf-8-sig')
    run_model('load', sample, engine, runtime / 'load', replay)
    heating_name = 'Zone Ideal Loads Supply Air Sensible Heating Energy'
    cooling_name = 'Zone Ideal Loads Supply Air Total Cooling Energy'
    names = [heating_name, cooling_name, index]
    names.extend(commands)
    load = SQL(runtime / 'load' / 'eplusout.sql', names)
    if not np.array_equal(free.times[:, 1:], load.times[:, 1:]):
        raise ValueError('Free-model and load-model calendars differ')
    if not np.allclose(load.get(index), np.arange(1, HOURS + 1), rtol=0, atol=1e-9):
        raise ValueError('Load-model EMS hour counter differs from replay order')
    actual = np.stack([load.get(name) for name in commands])
    if not np.allclose(actual, comfortable, rtol=0, atol=1e-9):
        raise ValueError('Load-model window commands differ from comfortable-opening replay')
    rooms[TARGETS[0]] = comfortable.sum(axis=1)
    for metric, name in [('heating_kWh', heating_name), ('cooling_kWh', cooling_name)]:
        rooms[metric] = [load.get(name, zone + '_Ideal', 'J').sum() / 3.6e6 for zone in controlled]
    total = rooms.heating_kWh + rooms.cooling_kWh
    rooms[TARGETS[1]] = total / rooms.area_m2
    hours = np.average(rooms[TARGETS[0]], weights=rooms.area_m2)
    return rooms, hours, total.sum() / rooms.area_m2.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sample_id', nargs='?', default='lhs_0001')
    parser.add_argument('--data', type=Path, default=ROOT.parent / '02_data' / 'samples.csv')
    parser.add_argument('--energyplus', default='energyplus')
    parser.add_argument('--output', type=Path, default=ROOT.parent / 'outputs')
    args = parser.parse_args()
    engine = shutil.which(args.energyplus)
    if not engine or '23.2' not in subprocess.check_output([engine, '--version'], text=True):
        parser.error('Specify EnergyPlus 23.2 with --energyplus')
    data = pd.read_csv(args.data, float_precision='round_trip')
    selected = data[data.sample_id == args.sample_id]
    if len(selected) != 1 or not args.sample_id.replace('_', '').isalnum():
        parser.error('Select a valid sample_id')
    with tempfile.TemporaryDirectory(prefix='anvp_') as tmp:
        if not tmp.isascii():
            parser.error('Use an ASCII-only TEMP path for EnergyPlus')
        rooms, h, intensity = simulate(selected.iloc[0], Path(engine).resolve(), Path(tmp))
    dest = args.output / args.sample_id
    dest.mkdir(parents=True, exist_ok=True)
    rooms.to_csv(dest / 'rooms.csv', index=False)
    annual = selected[['sample_id'] + FIELDS].copy()
    annual[TARGETS] = [h, intensity]
    annual.to_csv(dest / 'annual.csv', index=False)
    print(annual[['sample_id'] + TARGETS].to_string(index=False))


if __name__ == '__main__':
    main()
