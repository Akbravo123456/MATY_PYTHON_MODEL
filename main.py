from pyspark.sql import SparkSession
from pyspark.sql.functions import *
from pyspark.sql.types import *
from pyspark.ml.recommendation import ALS,ALSModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import StringIndexer
import pymongo
import json
import sys
from dotenv import load_dotenv
import os

load_dotenv()
MONGOURL = os.getenv("MONGO_URI") 

class RecommendationModel:
    def __init__(self):
        self.spark=SparkSession.builder.appName("RecommendationModel").getOrCreate()
        self.als_model=None
        self.user_mapping={}
        self.vendor_mapping={}

    def load_data(self):
        try:
            client = pymongo.MongoClient(MONGOURL)
            db = client.maty
            
        except Exception as e:
            return None, None
        
        orders = []
        profile_visits = []
    
        for collection_name in db.list_collection_names():
            collection = db[collection_name]
            sample = collection.find_one()
            total_docs = collection.count_documents({})

            if sample:
                if 'paymentStatus' in sample:
                    print(f"  Payment status: {sample['paymentStatus']}")
                if 'orderDetails' in sample:
                    print(f"  Order details keys: {list(sample['orderDetails'].keys()) if sample['orderDetails'] else 'None'}")
                if 'customerDetails' in sample:
                    print(f"  Customer details keys: {list(sample['customerDetails'].keys()) if sample['customerDetails'] else 'None'}")
            else:
                print(f"  Collection {collection_name} is empty")

            if sample and ('orderDetails' in sample or 'customerDetails' in sample):
                print(f"Found orders collection: {collection_name}")
                if 'paymentStatus' in sample:
                    orders = list(collection.find({"paymentStatus": "completed"}))
                    print(f"Found {len(orders)} completed orders")

                    all_orders = list(collection.find())
                    if all_orders:
                        payment_statuses = [order.get('paymentStatus', 'no_status') for order in all_orders]
                    cleaned_orders = []
                    for order in orders:
                        order_dict = order.copy()
                        if '_id' in order_dict:
                            order_dict['_id'] = str(order_dict['_id'])  

                        if 'orderDetails' in order_dict and 'totalAmount' in order_dict['orderDetails']:
                            amount = order_dict['orderDetails']['totalAmount']
                            if isinstance(amount, str):
                                try:
                                    order_dict['orderDetails']['totalAmount'] = float(amount)
                                except ValueError:
                                    order_dict['orderDetails']['totalAmount'] = 0.0
                            elif isinstance(amount, int):
                                order_dict['orderDetails']['totalAmount'] = float(amount)
                        
                        cleaned_orders.append(order_dict)
                    
                    orders = cleaned_orders
                else:
                    raw_orders = list(collection.find())
     
                    orders = []
                    for order in raw_orders:
                        order_dict = order.copy()
                        if '_id' in order_dict:
                            order_dict['_id'] = str(order_dict['_id'])
                        orders.append(order_dict)
                break
        
        for collection_name in db.list_collection_names():
            collection = db[collection_name]
            sample = collection.find_one()
            
            if sample and ('visitorIp' in sample or 'timestamp' in sample):
                raw_visits = list(collection.find())
                
                if raw_visits:
                    sample_visit = raw_visits[0]
                    if 'customerId' in sample_visit:
                        print(f"  Has customerId: {sample_visit['customerId']}")
                    if 'vendorId' in sample_visit:
                        print(f"  Has vendorId: {sample_visit['vendorId']}")
                
                profile_visits = []
                for visit in raw_visits:
                    visit_dict = visit.copy()
                    if '_id' in visit_dict:
                        visit_dict['_id'] = str(visit_dict['_id'])
                    if 'vendorId' in visit_dict:
                        visit_dict['vendorId'] = str(visit_dict['vendorId'])  # Convert ObjectId to string
                    profile_visits.append(visit_dict)
                break

        orders_schema = StructType([
        StructField("_id", StringType(), True),
        StructField("customerDetails", StructType([
            StructField("email", StringType(), True)
        ]), True),
        StructField("vendorId", StringType(), True),
        StructField("orderDetails", StructType([
            StructField("totalAmount", DoubleType(), True)  
        ]), True),
        StructField("orderStatus", StringType(), True),
        StructField("paymentStatus", StringType(), True)
       ])
    
        visits_schema = StructType([
        StructField("_id", StringType(), True),
        StructField("customerId", StringType(), True),
        StructField("vendorId", StringType(), True)
        ])

        orders_df=self.spark.createDataFrame(orders,schema=orders_schema)
        visits_df=self.spark.createDataFrame(profile_visits,schema=visits_schema)
        return orders_df,visits_df
    
    def training_data(self,orders_df,visits_df):
        order_rating=orders_df.select(
            col("customerDetails.email").alias("userId"),
            col("vendorId"),
            when(col("orderDetails.totalAmount").cast("double")>=1000,5.0)
            .when(col("orderDetails.totalAmount").cast("double")>=500,4.0)
            .when(col("orderDetails.totalAmount").cast("double")>=200,3.0)
            .otherwise(2.0)
            .alias("rating")
        )

        visits_with_customer = visits_df.filter(col("customerId").isNotNull())
        visits_without_customer = visits_df.filter(col("customerId").isNull())

        visits_rating = visits_with_customer.select(
            col("customerId").alias("userId"),
            col("vendorId"),
            lit(1.0).alias("rating")
        )

        all_ratings = order_rating.union(visits_rating)

        if all_ratings.count() == 0:
            return None

        users=all_ratings.select("userId").distinct()
        vendors=all_ratings.select("vendorId").distinct()

        user_indexer=StringIndexer(inputCol="userId",outputCol="userIdIndex")
        vendor_indexer=StringIndexer(inputCol="vendorId", outputCol="vendorIdIndex")

        user_model=user_indexer.fit(users)
        vendor_model=vendor_indexer.fit(vendors)

        indexed_ratings=user_model.transform(all_ratings)
        final_ratings=vendor_model.transform(indexed_ratings)

        user_mappings=user_model.labels
        vendor_mappings=vendor_model.labels

        for i,user in enumerate(user_mappings):
            self.user_mapping[user]=i
        for i,vendor in enumerate(vendor_mappings):
            self.vendor_mapping[vendor]=i

        return final_ratings.select("userIdIndex","vendorIdIndex","rating")
    
    def train_model(self,ratings_df):
        train,test=ratings_df.randomSplit([0.8,0.2],seed=42)

        als=ALS(userCol="userIdIndex",itemCol="vendorIdIndex",ratingCol="rating",coldStartStrategy="drop",implicitPrefs=False,nonnegative=True,maxIter=10,regParam=0.1,rank=50)
        self.als_model=als.fit(train)
        predictions=self.als_model.transform(test)
        evaluator=RegressionEvaluator(metricName='rmse',labelCol="rating",predictionCol="prediction")
        rmse=evaluator.evaluate(predictions)
        return self.als_model
    
    def recommendations(self,user_id,limit=10):
        if user_id not in self.user_mapping:
            return []
        
        user_index=self.user_mapping[user_id]
        user_df=self.spark.createDataFrame([(user_index,)],["userIdIndex"])

        recommendations=self.als_model.recommendForUserSubset(user_df,limit)
        recs=recommendations.collect()

        if not recs:
            return []
    
        user_recs=recs[0].recommendations
        formatted_recs=[]

        for rec in user_recs:
            vendor_id=list(self.vendor_mapping.keys())[list(self.vendor_mapping.values()).index(rec.vendorIdIndex)]
            formatted_recs.append({'vendorId':vendor_id,'score':float(rec.rating)})

        return formatted_recs
    
    def save_model(self,path="models/als_model"):
        self.als_model.save(path)

        mappings={'user_mapping':self.user_mapping,'vendor_mapping':self.vendor_mapping}

        with open(f"{path}/mappings.json",'w') as f:
            json.dump(mappings,f)
    
    def load_model(self, path="models/als_model"):
        self.als_model=ALSModel.load(path)
        
        with open(f"{path}/mappings.json",'r') as f:
            mappings=json.load(f)
        
        self.user_mapping=mappings['user_mapping']
        self.vendor_mapping=mappings['vendor_mapping']

if __name__ == "__main__":
    model = RecommendationModel()
    orders_df, visits_df = model.load_data()
    
    if orders_df is None or visits_df is None:
        sys.exit(0)

    ratings_df = model.training_data(orders_df, visits_df)
    
    if ratings_df is None:
        sys.exit(0)
    
    if ratings_df.count() == 0:
        sys.exit(0)
    
    als_model = model.train_model(ratings_df)

    real_users = orders_df.select("customerDetails.email").distinct().collect()
    if real_users:
        real_user_email = real_users[0].email
        recommendations = model.recommendations(real_user_email, limit=10)
        
    model.save_model()

    
    







 