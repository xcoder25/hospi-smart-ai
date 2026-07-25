from typing import Any, Dict, List, Optional, Type, Union
import logging

from sqlalchemy import select, delete, text
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel as PydanticBaseModel # Alias to avoid conflict with SQLAlchemy Base if it's named BaseModel

# Import settings, though not strictly needed for these generic functions,
# it's good practice for consistency and potential future use (e.g., specific timeouts).
from app.config import settings

logger = logging.getLogger(__name__)

# NOTE: The actual SQLAlchemy declarative base (e.g., `Base` from `app/models/base.py`)
# is not yet provided. For now, `Type[Any]` is used for the `model` argument to maintain
# type hinting compatibility, and `Any` for return types where a specific SQLAlchemy
# model instance would typically be expected. When `app/models/base.py` is created,
# this should be updated to `Type[Base]` and specific model types where appropriate.

class DatabaseTools:
    """
    A collection of asynchronous utility functions for performing common CRUD operations
    (Create, Retrieve, Update, Delete) on a database using SQLAlchemy AsyncSession.

    These tools are designed to be generic and work with any SQLAlchemy declarative model,
    making them reusable across different agents and workflows in the system.
    They encapsulate common database interaction patterns, promoting clean and
    consistent data access.
    """

    @staticmethod
    async def get_one_by_id(
        db: AsyncSession,
        model: Type[Any], # Type[Base] once Base is defined
        item_id: Any
    ) -> Optional[Any]: # Optional[Base]
        """
        Retrieves a single record from the database by its primary key ID.

        Args:
            db: The SQLAlchemy asynchronous session.
            model: The SQLAlchemy model class (e.g., `User`, `Patient`).
            item_id: The primary key value of the record to retrieve.

        Returns:
            The retrieved model instance if found, otherwise None.
        """
        logger.debug(f"Attempting to retrieve {model.__name__} with ID: {item_id}")
        result = await db.execute(select(model).where(model.id == item_id))
        item = result.scalar_one_or_none()
        if item:
            logger.debug(f"Found {model.__name__} with ID: {item_id}.")
        else:
            logger.debug(f"{model.__name__} with ID: {item_id} not found.")
        return item

    @staticmethod
    async def get_all(
        db: AsyncSession,
        model: Type[Any], # Type[Base]
        skip: int = 0,
        limit: int = 100,
        filters: Optional[Dict[str, Any]] = None,
        order_by: Optional[Union[str, List[str]]] = None
    ) -> List[Any]: # List[Base]
        """
        Retrieves multiple records from the database, with optional filtering,
        ordering, and pagination.

        Args:
            db: The SQLAlchemy asynchronous session.
            model: The SQLAlchemy model class.
            skip: The number of records to skip (for pagination). Defaults to 0.
            limit: The maximum number of records to return. Defaults to 100.
            filters: An optional dictionary of column_name: value pairs to filter by.
                     E.g., `{"status": "active", "patient_id": "P123"}`.
            order_by: An optional string or list of strings for ordering results.
                      Each string can be a column name or 'column_name desc' for descending.
                      E.g., `"created_at desc"` or `["name", "age desc"]`.

        Returns:
            A list of model instances.
        """
        logger.debug(f"Attempting to retrieve all {model.__name__}s "
                     f"with skip={skip}, limit={limit}, filters={filters}, order_by={order_by}")
        query = select(model)

        if filters:
            for key, value in filters.items():
                if hasattr(model, key):
                    query = query.where(getattr(model, key) == value)
                else:
                    logger.warning(f"Filter key '{key}' not found in model '{model.__name__}'. Ignoring.")

        if order_by:
            if isinstance(order_by, str):
                order_by = [order_by]
            for order_clause in order_by:
                parts = order_clause.split()
                column_name = parts[0]
                direction = parts[1].lower() if len(parts) > 1 else 'asc'

                if hasattr(model, column_name):
                    column = getattr(model, column_name)
                    if direction == 'desc':
                        query = query.order_by(column.desc())
                    else:
                        query = query.order_by(column.asc())
                else:
                    logger.warning(f"Order-by column '{column_name}' not found in model '{model.__name__}'. Ignoring.")

        query = query.offset(skip).limit(limit)

        result = await db.execute(query)
        items = result.scalars().all()
        logger.debug(f"Retrieved {len(items)} {model.__name__}s.")
        return list(items)

    @staticmethod
    async def create_record(
        db: AsyncSession,
        model: Type[Any], # Type[Base]
        data: Union[Dict[str, Any], PydanticBaseModel]
    ) -> Any: # Base
        """
        Creates a new record in the database.

        Args:
            db: The SQLAlchemy asynchronous session.
            model: The SQLAlchemy model class for the record to create.
            data: A dictionary or Pydantic model containing the data for the new record.

        Returns:
            The newly created and refreshed model instance.
        """
        if isinstance(data, PydanticBaseModel):
            data_dict = data.model_dump(exclude_unset=True) # Exclude unset fields for partial updates or optional fields
        else:
            data_dict = data

        logger.debug(f"Creating new {model.__name__} with data: {data_dict}")
        db_item = model(**data_dict)
        db.add(db_item)
        await db.commit()
        await db.refresh(db_item)
        logger.info(f"Successfully created {model.__name__} with ID: {getattr(db_item, 'id', 'N/A')}.")
        return db_item

    @staticmethod
    async def update_record(
        db: AsyncSession,
        model: Type[Any], # Type[Base]
        item_id: Any,
        data: Union[Dict[str, Any], PydanticBaseModel]
    ) -> Optional[Any]: # Optional[Base]
        """
        Updates an existing record in the database by its primary key ID.

        Args:
            db: The SQLAlchemy asynchronous session.
            model: The SQLAlchemy model class.
            item_id: The primary key value of the record to update.
            data: A dictionary or Pydantic model containing the fields and values to update.

        Returns:
            The updated and refreshed model instance if found, otherwise None.
        """
        db_item = await DatabaseTools.get_one_by_id(db, model, item_id)
        if not db_item:
            logger.warning(f"Failed to update: {model.__name__} with ID: {item_id} not found.")
            return None

        if isinstance(data, PydanticBaseModel):
            update_data = data.model_dump(exclude_unset=True)
        else:
            update_data = data

        logger.debug(f"Updating {model.__name__} (ID: {item_id}) with data: {update_data}")
        for key, value in update_data.items():
            if hasattr(db_item, key) and value is not None: # Only update if key exists and value is not None
                setattr(db_item, key, value)
        
        db.add(db_item) # Add to session if it was detached (e.g., after scalar_one_or_none)
        await db.commit()
        await db.refresh(db_item)
        logger.info(f"Successfully updated {model.__name__} with ID: {item_id}.")
        return db_item

    @staticmethod
    async def delete_record(
        db: AsyncSession,
        model: Type[Any], # Type[Base]
        item_id: Any
    ) -> bool:
        """
        Deletes a record from the database by its primary key ID.

        Args:
            db: The SQLAlchemy asynchronous session.
            model: The SQLAlchemy model class.
            item_id: The primary key value of the record to delete.

        Returns:
            True if the record was successfully deleted, False otherwise (e.g., not found).
        """
        db_item = await DatabaseTools.get_one_by_id(db, model, item_id)
        if not db_item:
            logger.warning(f"Failed to delete: {model.__name__} with ID: {item_id} not found.")
            return False

        logger.debug(f"Deleting {model.__name__} with ID: {item_id}")
        await db.delete(db_item)
        await db.commit()
        logger.info(f"Successfully deleted {model.__name__} with ID: {item_id}.")
        return True

if __name__ == "__main__":
    # This block allows for local testing of the DatabaseTools.
    # It requires a minimal SQLAlchemy setup and a test model.
    import asyncio
    from sqlalchemy import Column, Integer, String, Boolean
    from sqlalchemy.ext.declarative import declarative_base
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker
    import os

    # Setup basic logging for the test
    from app.core import logging as core_logging
    core_logging.setup_logging()

    # --- Test Setup for SQLAlchemy ---
    # Define a simple Base for testing purposes
    Base = declarative_base()

    # Define a simple test model
    class TestPatient(Base):
        __tablename__ = "test_patients"
        id = Column(Integer, primary_key=True, index=True)
        name = Column(String, index=True)
        age = Column(Integer)
        status = Column(String, default="active")
        is_admitted = Column(Boolean, default=False)

        def __repr__(self):
            return f"<TestPatient(id={self.id}, name='{self.name}', age={self.age}, status='{self.status}', is_admitted={self.is_admitted})>"

    # Use a separate SQLite database for testing this module
    TEST_DATABASE_URL = "sqlite+aiosqlite:///./test_database_tools.db"
    
    # Clean up old test db if exists
    if os.path.exists("./test_database_tools.db"):
        os.remove("./test_database_tools.db")
        print("Cleaned up old test_database_tools.db")

    test_engine = create_async_engine(TEST_DATABASE_URL, echo=True)
    TestAsyncSessionLocal = async_sessionmaker(test_engine, expire_on_commit=False, class_=AsyncSession)

    async def init_test_db():
        """Initializes the test database and creates tables."""
        async with test_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("Test database initialized and tables created.")

    async def get_test_db() -> AsyncSession:
        """Provides a test database session."""
        async with TestAsyncSessionLocal() as session:
            yield session
    
    # Wrapper to run dependency-injected functions for testing
    async def run_with_test_db(func):
        async for session in get_test_db():
            return await func(session)

    # --- Pydantic Schema for TestPatient ---
    class PatientCreate(PydanticBaseModel):
        name: str
        age: int
        is_admitted: Optional[bool] = False
        status: Optional[str] = "active"

    class PatientUpdate(PydanticBaseModel):
        name: Optional[str] = None
        age: Optional[int] = None
        is_admitted: Optional[bool] = None
        status: Optional[str] = None


    async def main_test_database_tools():
        """
        Main function to run tests for the DatabaseTools class.
        """
        print("\n--- DatabaseTools Module Test Start ---")
        await init_test_db()

        # Instantiate a mock Pydantic model for creation
        mock_patient_data = PatientCreate(name="John Doe", age=30, is_admitted=True)
        
        # Test 1: Create a record
        print("\n--- Test 1: Create Record ---")
        created_patient = await run_with_test_db(lambda db: DatabaseTools.create_record(db, TestPatient, mock_patient_data))
        print(f"Created Patient: {created_patient}")
        assert created_patient.name == "John Doe"
        assert created_patient.id is not None
        print("-" * 30)

        # Test 2: Get one by ID
        print("\n--- Test 2: Get One by ID ---")
        retrieved_patient = await run_with_test_db(lambda db: DatabaseTools.get_one_by_id(db, TestPatient, created_patient.id))
        print(f"Retrieved Patient: {retrieved_patient}")
        assert retrieved_patient is not None
        assert retrieved_patient.name == "John Doe"
        print("-" * 30)

        # Test 3: Update a record
        print("\n--- Test 3: Update Record ---")
        updated_data = PatientUpdate(age=31, status="inactive")
        updated_patient = await run_with_test_db(lambda db: DatabaseTools.update_record(db, TestPatient, created_patient.id, updated_data))
        print(f"Updated Patient: {updated_patient}")
        assert updated_patient is not None
        assert updated_patient.age == 31
        assert updated_patient.status == "inactive"
        print("-" * 30)

        # Test 4: Create more records for `get_all`
        print("\n--- Test 4: Create More Records ---")
        await run_with_test_db(lambda db: DatabaseTools.create_record(db, TestPatient, PatientCreate(name="Jane Smith", age=25, status="active")))
        await run_with_test_db(lambda db: DatabaseTools.create_record(db, TestPatient, PatientCreate(name="Alice Brown", age=45, status="active", is_admitted=True)))
        print("Added two more patients.")
        print("-" * 30)

        # Test 5: Get all records with pagination and filters
        print("\n--- Test 5: Get All Records ---")
        all_patients = await run_with_test_db(lambda db: DatabaseTools.get_all(db, TestPatient))
        print(f"All Patients ({len(all_patients)}): {all_patients}")
        assert len(all_patients) == 3
        
        print("\n--- Test 5a: Get All (limit 1, skip 1) ---")
        paginated_patients = await run_with_test_db(lambda db: DatabaseTools.get_all(db, TestPatient, skip=1, limit=1))
        print(f"Paginated Patients (skip 1, limit 1): {paginated_patients}")
        assert len(paginated_patients) == 1
        
        print("\n--- Test 5b: Get All (status=active) ---")
        active_patients = await run_with_test_db(lambda db: DatabaseTools.get_all(db, TestPatient, filters={"status": "active"}))
        print(f"Active Patients ({len(active_patients)}): {active_patients}")
        assert len(active_patients) == 2
        assert all(p.status == "active" for p in active_patients)
        
        print("\n--- Test 5c: Get All (is_admitted=True) ---")
        admitted_patients = await run_with_test_db(lambda db: DatabaseTools.get_all(db, TestPatient, filters={"is_admitted": True}))
        print(f"Admitted Patients ({len(admitted_patients)}): {admitted_patients}")
        assert len(admitted_patients) == 2
        
        print("\n--- Test 5d: Get All (order by age desc) ---")
        patients_by_age_desc = await run_with_test_db(lambda db: DatabaseTools.get_all(db, TestPatient, order_by="age desc"))
        print(f"Patients by age (desc): {patients_by_age_desc}")
        assert patients_by_age_desc[0].age == 45
        assert patients_by_age_desc[1].age == 31 # John Doe was updated to 31
        assert patients_by_age_desc[2].age == 25

        print("-" * 30)

        # Test 6: Delete a record
        print("\n--- Test 6: Delete Record ---")
        delete_success = await run_with_test_db(lambda db: DatabaseTools.delete_record(db, TestPatient, created_patient.id))
        print(f"Delete success for ID {created_patient.id}: {delete_success}")
        assert delete_success is True

        # Verify deletion
        deleted_patient = await run_with_test_db(lambda db: DatabaseTools.get_one_by_id(db, TestPatient, created_patient.id))
        print(f"Attempt to retrieve deleted patient: {deleted_patient}")
        assert deleted_patient is None
        
        remaining_patients = await run_with_test_db(lambda db: DatabaseTools.get_all(db, TestPatient))
        print(f"Remaining Patients ({len(remaining_patients)}): {remaining_patients}")
        assert len(remaining_patients) == 2
        print("-" * 30)

        # Test 7: Delete non-existent record
        print("\n--- Test 7: Delete Non-Existent Record ---")
        delete_fail = await run_with_test_db(lambda db: DatabaseTools.delete_record(db, TestPatient, 999))
        print(f"Delete attempt for non-existent ID 999: {delete_fail}")
        assert delete_fail is False
        print("-" * 30)

        print("\n--- DatabaseTools Module Test End ---")
        await test_engine.dispose()
        if os.path.exists("./test_database_tools.db"):
            os.remove("./test_database_tools.db")
            print("Cleaned up test_database_tools.db after tests.")

    asyncio.run(main_test_database_tools())
