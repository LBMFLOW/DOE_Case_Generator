# DOE Case Generator

Generate constrained DOE cases from parameter and condition CSV files using Latin
Hypercube Monte Carlo sampling.

## Inputs

Parameter CSV columns are case-insensitive. The generator accepts either separate
bounds:

```csv
name,unit,min,max
T_coolant,C,20,80
T_target,C,30,70
```

or a range column:

```csv
parameter_name,parameter_unit,parameter_range
T_coolant,C,20:80
T_target,C,30 to 70
```

Condition CSV files use one condition expression per row:

```csv
condition
T_coolant > T_target
flow_rate >= 2
```

Conditions support comparisons, `and`, `or`, `not`, arithmetic, and the safe
functions `abs`, `min`, `max`, and `round`. Parameter names used in conditions
should be valid Python identifiers, such as `T_coolant`. If a name contains
spaces or symbols, use its generated identifier alias, for example `coolant_temp`
for `coolant temp`.

## Usage

```powershell
python .\doe_case_generator.py `
  --parameters .\sample_parameters.csv `
  --conditions .\sample_conditions.csv `
  --cases 25 `
  --output .\doe_cases.csv `
  --seed 42
```

The output CSV contains `case_id` and one column per parameter. By default,
units are appended to the output headers. Use `--header-style name` to write
plain parameter names.

## Notes

When constraints are present, the script generates Latin Hypercube candidate
batches and rejects candidates that do not satisfy every condition. If the
feasible design space is small, increase `--batch-multiplier` or
`--max-attempts`.
