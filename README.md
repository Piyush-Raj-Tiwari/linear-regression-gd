## Installation

Create a virtual environment and install requirements:

```bash
python -m venv venv
source venv/bin/activate  # macOS / Linux
venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

## Running the example

```bash
python examples/run_example.py
```

## Running tests

```bash
pytest
```

## Project Layout

See the top of this repository for the recommended project layout. The
`linear_regression_gd` package contains the modelling code while the
`examples/` and `tests/` folders show usage and simple unit tests.
