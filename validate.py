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
