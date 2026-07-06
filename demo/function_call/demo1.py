def get_weather(city:str, date:str = "今天") -> dict:

    weather_db = {
        "北京":{"temperature": "18度", "condition":"晴","humidity": "35%", "wind": "北风3级"},
        "上海":{"temperature":"20度", "condition":"阴天","humidity":"40%", "wind": "北风2级"},
        "广州": {"temperature": "28°C", "condition": "阵雨", "humidity": "80%", "wind": "南风3级"},
        "深圳": {"temperature": "27°C", "condition": "多云转晴", "humidity": "72%", "wind": "微风"},
        "杭州": {"temperature": "20°C", "condition": "阴", "humidity": "70%", "wind": "东风1级"},
        "成都": {"temperature": "16°C", "condition": "小雨", "humidity": "85%", "wind": "微风"}

    }

    info = weather_db.get(city,{"temperature": "18度", "condition":"晴","humidity": "35%", "wind": "北风3级"})

    return{
        "city":city,
        "date":date,
        "temperature": info["temperature"],
        "condition": info["condition"],
        "humidity":info["humidity"],
        "wind":info["wind"],

}

tools = [                                    # 列表
    {                                        # 工具1
        "type": "function",                 # ┐
        "function": {                        # ┘ 这俩并列
            "name": "get_weather",           # ┐
            "description": "...",             # │
            "parameters": {                   # ┘ 这仨并列
                "type": "object",            # ┐
                "properties": {               # │
                    "city": {                 # │  city 和 date 并列
                        "type": "string",    # │  ┐
                        "description": "...",# │  ┘ type 和 description 并列
                    },                        # │
                    "date": {                 # │
                        "type": "string",    # │
                        "description": "...", # │
                    },                        # ┘
                },                            # │
                "required": ["city"],         # ┘ type、properties、required 并列
            },
        },
    }
]

functions = {
    "get_weather":get_weather,
}

result = get_weather("上海");
print(result)