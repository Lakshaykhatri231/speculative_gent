"""
test_evaluator.py — Run this from SpeculatingAgent/ to find exactly where
the evaluator import chain breaks.

Usage:
    python test_evaluator.py
"""
import sys
import os

print("=" * 60)
print("STEP 1: Checking CSV files exist")
print("=" * 60)

db = os.path.join("TravelPlanner", "database")
csvs = {
    "flights":             os.path.join(db, "flights",             "clean_Flights_2022.csv"),
    "accommodations":      os.path.join(db, "accommodations",      "clean_accommodations_2022.csv"),
    "restaurants":         os.path.join(db, "restaurants",         "clean_restaurant_2022.csv"),
    "attractions":         os.path.join(db, "attractions",         "attractions.csv"),
    "googleDistanceMatrix":os.path.join(db, "googleDistanceMatrix","distance.csv"),
    "citySet":             os.path.join(db, "background",          "citySet_with_states.txt"),
}
all_exist = True
for name, path in csvs.items():
    exists = os.path.exists(path)
    print(f"  {'✅' if exists else '❌'} {name}: {path}")
    if not exists:
        all_exist = False

print()

print("=" * 60)
print("STEP 2: Setting sys.path")
print("=" * 60)
_TP_ROOT  = os.path.abspath("TravelPlanner")
_EVAL_DIR = os.path.join(_TP_ROOT, "evaluation")
for p in [_EVAL_DIR, _TP_ROOT, os.path.abspath(".")]:
    sys.path.insert(0, p)
    print(f"  Added: {p}")
print()

print("=" * 60)
print("STEP 3: chdir to evaluation/")
print("=" * 60)
orig_dir = os.getcwd()
os.chdir(_EVAL_DIR)
print(f"  Working dir now: {os.getcwd()}")
print()

print("=" * 60)
print("STEP 4: Import tools one by one")
print("=" * 60)

try:
    from tools.flights.apis import Flights
    print("  ✅ Flights class imported")
except Exception as e:
    print(f"  ❌ Flights import failed: {e}")

try:
    from tools.accommodations.apis import Accommodations
    print("  ✅ Accommodations class imported")
except Exception as e:
    print(f"  ❌ Accommodations import failed: {e}")

try:
    from tools.restaurants.apis import Restaurants
    print("  ✅ Restaurants class imported")
except Exception as e:
    print(f"  ❌ Restaurants import failed: {e}")

try:
    from tools.attractions.apis import Attractions
    print("  ✅ Attractions class imported")
except Exception as e:
    print(f"  ❌ Attractions import failed: {e}")

try:
    from tools.googleDistanceMatrix.apis import GoogleDistanceMatrix
    print("  ✅ GoogleDistanceMatrix class imported")
except Exception as e:
    print(f"  ❌ GoogleDistanceMatrix import failed: {e}")

print()

print("=" * 60)
print("STEP 5: Instantiate tools (this is where CSV loading happens)")
print("=" * 60)

try:
    flight = Flights()
    print("  ✅ Flights() instantiated")
except Exception as e:
    print(f"  ❌ Flights() failed: {type(e).__name__}: {e}")

try:
    accommodation = Accommodations()
    print("  ✅ Accommodations() instantiated")
except Exception as e:
    print(f"  ❌ Accommodations() failed: {type(e).__name__}: {e}")

try:
    restaurants = Restaurants()
    print("  ✅ Restaurants() instantiated")
except Exception as e:
    print(f"  ❌ Restaurants() failed: {type(e).__name__}: {e}")

try:
    attractions = Attractions()
    print("  ✅ Attractions() instantiated")
except Exception as e:
    print(f"  ❌ Attractions() failed: {type(e).__name__}: {e}")

try:
    gdm = GoogleDistanceMatrix()
    print("  ✅ GoogleDistanceMatrix() instantiated")
except Exception as e:
    print(f"  ❌ GoogleDistanceMatrix() failed: {type(e).__name__}: {e}")

print()

print("=" * 60)
print("STEP 6: Import commonsense_constraint")
print("=" * 60)
try:
    from commonsense_constraint import evaluation as commonsense_eval
    print("  ✅ commonsense_constraint imported successfully")
except Exception as e:
    print(f"  ❌ commonsense_constraint failed: {type(e).__name__}: {e}")

print()

print("=" * 60)
print("STEP 7: Import hard_constraint")
print("=" * 60)
try:
    from hard_constraint import evaluation as hard_eval
    print("  ✅ hard_constraint imported successfully")
except Exception as e:
    print(f"  ❌ hard_constraint failed: {type(e).__name__}: {e}")

print()

os.chdir(orig_dir)
print("=" * 60)
print("DONE — share the output above to diagnose the issue")
print("=" * 60)
