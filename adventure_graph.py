import os
from pathlib import Path

from kumo.engine import FileConnector, Graph, Table, configure
from kumoapi.graph import Edge
from kumoapi.typing import Dtype, Stype

input_dir = Path(os.environ["ADVENTUREWORKS_DATA"]).expanduser().resolve()
scratch_dir = Path(os.environ["KUMO_SCRATCH"]).expanduser().resolve()
configure(scratch_dir=scratch_dir)
connector = FileConnector(root_dir=str(input_dir))

customer = Table.from_source_table(
    connector["Customer"], ["CustomerID", "StoreID", "TerritoryID"],
    primary_key="CustomerID",
)
customer = customer.with_column("StoreID", stype=Stype.categorical)
customer = customer.with_column("TerritoryID", stype=Stype.categorical)
product = Table.from_source_table(
    connector["Product"],
    ["ProductID", "Name", "Color", "ProductLine", "Class", "StandardCost", "ListPrice"],
    primary_key="ProductID",
)
product = product.with_column("Name", stype=Stype.text)
for column in ["Color", "ProductLine", "Class"]:
    product = product.with_column(column, stype=Stype.categorical)
for column in ["StandardCost", "ListPrice"]:
    product = product.with_column(column, stype=Stype.numerical)
sales_order_header = Table.from_source_table(
    connector["SalesOrderHeader"],
    ["SalesOrderID", "CustomerID", "OrderDate", "OnlineOrderFlag", "TerritoryID", "SubTotal", "TotalDue"],
    primary_key="SalesOrderID", time_column="OrderDate",
)
sales_order_header = sales_order_header.with_column("CustomerID", stype=Stype.ID)
sales_order_header = sales_order_header.with_column("OrderDate", dtype=Dtype.date)
sales_order_header = sales_order_header.with_column("OnlineOrderFlag", stype=Stype.categorical)
sales_order_header = sales_order_header.with_column("TerritoryID", stype=Stype.categorical)
sales_order_header = sales_order_header.with_column("SubTotal", stype=Stype.numerical)
sales_order_header = sales_order_header.with_column("TotalDue", stype=Stype.numerical)
sales_order_detail = Table.from_source_table(
    connector["SalesOrderDetail"],
    ["SalesOrderDetailID", "SalesOrderID", "CustomerID", "ProductID", "ModifiedDate", "OrderQty", "UnitPrice", "LineTotal"],
    primary_key="SalesOrderDetailID", time_column="ModifiedDate",
)
sales_order_detail = sales_order_detail.with_column("SalesOrderID", stype=Stype.ID)
sales_order_detail = sales_order_detail.with_column("CustomerID", stype=Stype.ID)
sales_order_detail = sales_order_detail.with_column("ProductID", stype=Stype.ID)
sales_order_detail = sales_order_detail.with_column("ModifiedDate", dtype=Dtype.date)
sales_order_detail = sales_order_detail.with_column("OrderQty", stype=Stype.numerical)
sales_order_detail = sales_order_detail.with_column("UnitPrice", stype=Stype.numerical)
sales_order_detail = sales_order_detail.with_column("LineTotal", stype=Stype.numerical)


graph = Graph(
    tables=[customer, product, sales_order_header, sales_order_detail],
    edges=[
        Edge(
            src_table="SalesOrderHeader", fkey="CustomerID", dst_table="Customer"
        ),
        Edge(
            src_table="SalesOrderDetail",
            fkey="SalesOrderID",
            dst_table="SalesOrderHeader",
        ),
        Edge(
            src_table="SalesOrderDetail", fkey="CustomerID", dst_table="Customer"
        ),
        Edge(
            src_table="SalesOrderDetail", fkey="ProductID", dst_table="Product"
        ),
    ],
)
graph.validate()
snapshot = graph.snapshot()

print("Tables:", [table.table_name for table in graph.tables])
print("Snapshot:", snapshot.id)
print("Index directory:", snapshot.index_path)

