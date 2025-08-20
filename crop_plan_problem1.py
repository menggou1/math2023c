import pandas as pd
import pulp

# 1. 读入数据（请将文本另存为csv或用pd.read_csv(StringIO(内容))直接读取）
plots = pd.read_csv('mnt/乡村的现有耕地.csv', encoding='utf-8')  # 地块名称,地块类型,地块面积/亩
planting_2023 = pd.read_csv('mnt/2023年的农作物种植情况.csv', encoding='gbk')  # 地块类型,种植地块,作物编号,作物名称,作物类型,种植面积/亩,种植季次
crop_params = pd.read_csv('mnt/2023年统计的相关数据.csv', encoding='utf-8')  # 作物编号,作物名称,地块类型,种植季次,亩产量/斤,种植成本/(元/亩),平均单价/(元/斤)
crop_adapt = pd.read_csv('mnt/乡村种植的农作物.csv', sep='\t', encoding='utf-8')  # 作物编号,作物名称,作物类型,种植耕地

years = list(range(2024, 2031))
seasons = ["单季", "第一季", "第二季"]

# 豆类编号
bean_ids = crop_adapt[crop_adapt['作物类型'].str.contains("豆")]['作物编号'].unique().tolist()


# 2. 作物-地块-季节适应性字典
def is_suitable(plot_type, crop_id, season):
    # 查找crop_adapt里作物编号的适宜耕地和季节
    row = crop_adapt[crop_adapt['作物编号'] == crop_id]
    if row.empty:
        return False
    field = str(row.iloc[0]['种植耕地'])
    # 允许的耕地类型
    allowed_types = [s.strip() for s in field.replace('\n', ',').replace(' ', '').split(',')]
    # 特定季节限制
    if plot_type.strip().startswith("平旱地") or plot_type.strip().startswith("梯田") or plot_type.strip().startswith(
            "山坡地"):
        return (plot_type.strip() in allowed_types) and (season == "单季")
    # 水浇地与大棚
    if plot_type.strip() == "水浇地":
        if field.find("第一季") != -1 or field.find("第二季") != -1:
            return season in field
        else:
            return (plot_type.strip() in allowed_types)
    if plot_type.strip().startswith("普通大棚") or plot_type.strip() == "智慧大棚":
        return plot_type.strip() in field and (season in field or "第一季" in field or "第二季" in field)
    return False


# 3. 参数查询函数
def get_param(crop_id, plot_type, season, col):
    # 智慧大棚第一季用普通大棚第一季参数
    if plot_type == "智慧大棚" and season == "第一季":
        plot_type = "普通大棚 "
    row = crop_params[(crop_params['作物编号'] == crop_id) &
                      (crop_params['地块类型'].str.strip() == plot_type.strip()) &
                      (crop_params['种植季次'] == season)]
    if not row.empty:
        return float(row.iloc[0][col])
    return None


# 4. 建立模型
model = pulp.LpProblem("CropPlanProblem1", pulp.LpMaximize)
x = {}  # 决策变量

for _, plot in plots.iterrows():
    plot_id, plot_type, area = plot['地块名称'], plot['地块类型'], plot['地块面积/亩']
    for year in years:
        for season in seasons:
            for _, crop in crop_adapt.iterrows():
                crop_id = crop['作物编号']
                if is_suitable(plot_type, crop_id, season):
                    key = (plot_id, year, season, crop_id)
                    x[key] = pulp.LpVariable(f"x_{plot_id}_{year}_{season}_{crop_id}", 0, area)


# 读入销售上限
limits_df = pd.read_csv('mnt/2023年产量.csv', encoding='gbk')
name2limit = dict(zip(limits_df['作物名称'], limits_df['销售上限/斤']))

# 建立作物编号到名称的映射
id2name = dict(zip(crop_adapt['作物编号'], crop_adapt['作物名称']))
# 5. 目标函数
profit_terms = []
sold_vars = {}
# 构建目标函数
for year in years:
    for _, crop in crop_adapt.iterrows():
        crop_id = crop['作物编号']
        crop_name = crop['作物名称']
        # sale_limit = name2limit.get(crop_name, 1e9)
        sale_limit = 1e11
        prod_expr = []
        cost_expr = []
        price = None
        for _, plot in plots.iterrows():
            plot_id, plot_type = plot['地块名称'], plot['地块类型']
            for season in seasons:
                key = (plot_id, year, season, crop_id)
                if key in x:
                    yield_per_mu = get_param(crop_id, plot_type, season, '亩产量/斤')
                    cost_per_mu = get_param(crop_id, plot_type, season, '种植成本/(元/亩)')
                    price = get_param(crop_id, plot_type, season, '平均单价/(元/斤)')
                    if yield_per_mu and cost_per_mu and price:
                        prod_expr.append(x[key] * yield_per_mu)
                        cost_expr.append(x[key] * cost_per_mu)
        total_prod = pulp.lpSum(prod_expr)
        total_cost = pulp.lpSum(cost_expr)
        sold = pulp.LpVariable(f"sold_{year}_{crop_id}", 0)
        model += sold <= total_prod
        model += sold <= sale_limit
        if price:
            profit_terms.append(price * sold - total_cost)

model += pulp.lpSum(profit_terms)

# 6. 地块面积约束
for _, plot in plots.iterrows():
    plot_id, area = plot['地块名称'], plot['地块面积/亩']
    for year in years:
        for season in seasons:
            model += pulp.lpSum([
                x[(plot_id, year, season, crop_id)]
                for crop_id in crop_adapt['作物编号']
                if (plot_id, year, season, crop_id) in x
            ]) <= area

# 新增二进制变量
min_area = 10  # 你可以根据实际情况设定
z = {}
for key in x:
    plot_id = key[0]
    area = float(plots[plots['地块名称']==plot_id]['地块面积/亩'].iloc[0])
    z[key] = pulp.LpVariable(f"z_{'_'.join(map(str,key))}", cat='Binary')
    model += x[key] <= area * z[key]
    model += x[key] >= min_area * z[key]

# 连作约束：同地同季同作物两年不能都种
for _, plot in plots.iterrows():
    plot_id = plot['地块名称']
    for y in years[1:]:
        for season in seasons:
            for crop_id in crop_adapt['作物编号']:
                k_now = (plot_id, y, season, crop_id)
                k_prev = (plot_id, y-1, season, crop_id)
                if k_now in z and k_prev in z:
                    model += z[k_now] + z[k_prev] <= 1

# 8. 三年内豆类轮作
for _, plot in plots.iterrows():
    plot_id = plot['地块名称']
    for start in range(2024, 2029):
        bean_area = pulp.lpSum([
            x[(plot_id, year, season, bean_id)]
            for year in range(start, start + 3)
            for season in seasons
            for bean_id in bean_ids
            if (plot_id, year, season, bean_id) in x
        ])
        model += bean_area >= 1e-3

# 9. 求解
model.solve()

# 10. 输出最优解
result = []
for key, var in x.items():
    if var.varValue and var.varValue > 1e-3:
        plot_id, year, season, crop_id = key
        result.append({'地块': plot_id, '年份': year, '季节': season,
                       '作物编号': crop_id, '面积_亩': var.varValue})
result_df = pd.DataFrame(result)
result_df.to_csv('result1_1.csv', index=False)
print(result_df)
print("最优总利润：", pulp.value(model.objective))
print("模型求解状态：", pulp.LpStatus[model.status])
