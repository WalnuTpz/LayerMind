TASKS = dict(excavation="挖方复核", flooding="漫流进水", seating="座席通视", mirrors="镜面巡检",
             fiber="光纤追踪", pcb="PCB 返修", scheduling="车辆错峰", cold_chain="冷链接驳",
             bayonet="卡口旋入", probe="探头检修")


def task_for(item):
    if type(item) is not int or not 1 <= item <= 40:
        raise ValueError("题号必须在 01–40")
    return tuple(TASKS)[(item - 1) // 4]
