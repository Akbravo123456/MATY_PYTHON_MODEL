import argparse
import json
import sys
import os
from pyspark.sql import SparkSession
from pyspark.ml.recommendation import ALSModel
import pandas as pd

def load_model():
    try:
        spark = SparkSession.builder.appName("RecommendationModel").getOrCreate()
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, "models/als_model")
        model = ALSModel.load(model_path)
        return model, spark

    except Exception as e:
        return None, None
    
def load_mappings():
    try:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        mappings_path = os.path.join(script_dir, "models/als_model/mappings.json")
        with open(mappings_path,"r") as f:
            mappings=json.load(f)
        return mappings
    except Exception as e:
        return {"user_mapping":{},"vendor_mapping":{}}    

def get_recommendations_for_user(user_index, limit):
    try:
        model, spark = load_model()
        if not all([spark, model]):
            return []
        
        user_df = spark.createDataFrame([(user_index,)], ["userIdIndex"])
        recommendations = model.recommendForUserSubset(user_df, limit)

        if recommendations.count() > 0:
            user_recs = recommendations.collect()[0]
            recs = user_recs.recommendations


            if recs and len(recs) > 0:
                result = []
                for rec in recs:
                    try:
                        vendor_id = rec['vendorIdIndex'] if 'vendorIdIndex' in rec else (rec['item'] if 'item' in rec else rec['id'])
                        rating = rec['rating']
                        
                        if vendor_id is not None and rating is not None:
                            result.append({
                                "vendorId": str(vendor_id), 
                                "confidence": float(rating), 
                                "reason": "Based on your preferences"
                            })
                    except Exception as e:
                        continue

                result.sort(key=lambda x: x['confidence'], reverse=True)

        else:
            result = []

        spark.stop()
        return result        

    except Exception as e:
        if 'spark' in locals():
            spark.stop()
        return []
    
def get_user_index_from_email(email, mappings):
    try:
        user_mapping = mappings.get("user_mapping", {})
        return user_mapping.get(email)
    except:
        return None

def convert_model_indices_to_real_ids(recommendations,mappings):
    try:
        vendor_mapping=mappings.get("vendor_mapping",{})
        reverse_vendor_mapping={v: k for k,v in vendor_mapping.items()}

        converted_recommendations=[]
        for rec in recommendations:
            vendor_index=int(rec["vendorId"])
            real_vendor_id=reverse_vendor_mapping.get(vendor_index)

            if real_vendor_id:
                converted_recommendations.append({"vendorId":real_vendor_id,"confidence":rec["confidence"],"reason":rec["reason"]})

        return converted_recommendations  

    except Exception as e:
        return recommendations

def main():
    parser = argparse.ArgumentParser(description="Get ALS recommendations from trained model")
    parser.add_argument("--user_index", type=int, help="User index in the model")
    parser.add_argument("--user_email", type=str, help="User email")
    parser.add_argument("--limit", type=int, default=6, help="Number of recommendations to return")
    parser.add_argument("--fallback", action="store_true", help="Use fallback recommendations")
    
    args = parser.parse_args()

    result = {"success": False,"recommendations": [],"count": 0,"message": "No arguments provided"}
    
    try:
        if args.user_index is not None:
            recommendations = get_recommendations_for_user(args.user_index, args.limit)
            if recommendations:
                mappings = load_mappings()
                final_recommendations = convert_model_indices_to_real_ids(recommendations, mappings)
                result = {
                    "success": True,
                    "recommendations": final_recommendations,
                    "count": len(final_recommendations),
                    "user_index": args.user_index,
                    "source": "als_model"
                }
            else:
                result = {
                    "success": False,
                    "recommendations": [],
                    "count": 0,
                    "user_index": args.user_index,
                    "message": "No recommendations found",
                    "source": "als_model"
                }
        elif args.user_email:
            mappings = load_mappings()
            user_index = get_user_index_from_email(args.user_email, mappings)

            if user_index is not None:
                recommendations = get_recommendations_for_user(user_index, args.limit)
                if recommendations:
                    final_recommendations = convert_model_indices_to_real_ids(recommendations, mappings)
                    result = {
                        "success": True,
                        "recommendations": final_recommendations,
                        "count": len(final_recommendations),
                        "user_email": args.user_email,
                        "user_index": user_index,
                        "source": "als_model"
                    }
                else:
                    result = {
                        "success": False,
                        "recommendations": [],
                        "count": 0,
                        "user_email": args.user_email,
                        "message": "No recommendations found",
                        "source": "als_model"
                    }
            else:
                if not mappings.get('user_mapping') and not mappings.get('vendor_mapping'):
                    result = {
                        "success": False,
                        "recommendations": [],
                        "count": 0,
                        "user_email": args.user_email,
                        "message": "Model not trained yet - no data available",
                        "source": "als_model"
                    }
                else:
                    result = {
                        "success": False,
                        "recommendations": [],
                        "count": 0,
                        "user_email": args.user_email,
                        "message": "User not found in model - model may be outdated",
                        "source": "als_model"
                }
        else:
            result = {
                "success": False,
                "recommendations": [],
                "count": 0,
                "message": "No valid arguments provided. Use --user_email or --user_index",
                "source": "als_model"
            }
        
    except Exception as e:
        error_result = {
            "success": False,
            "error": str(e),
            "recommendations": [],
            "count": 0
        }
        sys.exit(1)

if __name__ == "__main__":
    main()
 