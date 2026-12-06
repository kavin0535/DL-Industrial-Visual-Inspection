
from src.database import (
    initialize_database,
    save_inspection,
    get_inspection_history,
    get_inspection_summary
)


print("Initializing database...")

initialize_database()

print("Database initialized successfully!")


print("\nSaving sample inspection...")

inspection_id = save_inspection(
    filename="sample_casting_image.jpeg",
    predicted_class="defective",
    confidence=0.985,
    status="FAIL",
    defective_probability=0.985,
    non_defective_probability=0.015
)

print("Inspection saved!")
print("Inspection ID:", inspection_id)


print("\n========== INSPECTION HISTORY ==========")

history = get_inspection_history()

for record in history:
    print(record)


print("\n========== INSPECTION SUMMARY ==========")

summary = get_inspection_summary()

for key, value in summary.items():
    print(f"{key}: {value}")


print("\nDATABASE TEST PASSED!")
