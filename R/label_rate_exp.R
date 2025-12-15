setwd("G:/workspace/independ_exp/R")
# 加载必要的库
library(ggplot2)
library(readxl)
library(dplyr)
library(tidyr)
library(sysfonts)
library(showtext)
font_add(
  family = "Times New Roman",
  regular = "C:/Windows/Fonts/times.ttf",
  bold = "C:/Windows/Fonts/timesbd.ttf",
  italic = "C:/Windows/Fonts/timesi.ttf",
  bolditalic = "C:/Windows/Fonts/timesbi.ttf"
)
showtext_auto()

# 读取数据
df <- read.csv("label_rate_cora.csv")

# 将数据转为长格式
df_long <- pivot_longer(df,
                        cols = everything(),
                        names_to = c(".value", "group"),
                        names_pattern = "([xy])([0-9]+)")

# 添加底部值（起点）
df_long <- df_long %>%
  mutate(ymin = 55,  # 起点
         height = y - ymin)

# #1d52a1 #716db2 #65c8cc #72c15a #f0e94b #f3793b #c6519f
color_gp = c("1" ="#1d52a1","2" ="#716db2","3" ="#65c8cc","4" ="#72c15a","5" ="#f0e94b","6" ="#f3793b","7" ="#c6519f" )
labels_gp =c("1" = expression(Intersection), "2" = expression(Self-training), "3" = expression(InfoGNN),"4" = expression(CG^3),"5" = expression(CGPN),"6" = expression(GCN-PCL),"7" = expression(DiFac))


# 绘图
p <-ggplot(df_long, aes(x = factor(x), y = height, fill = group)) +
  geom_col(position = "dodge") +
  scale_y_continuous(labels = function(x) x + 55) +
    scale_fill_manual(
    values =color_gp,       # 自定义颜色
    labels = labels_gp         # 自定义图例标签
  ) +
  labs(title = "", y = "Acc(%)", x = "", color="",fill=NULL) +
  theme_light()+
   theme(plot.title = element_text(hjust = 0, angle = 0, vjust = -0.5,margin = margin(t = 0, r = 0, b = 10, l = 0),family = "Times New Roman",size="16"),  # 左上角模拟y轴title
   axis.title.x = element_text(margin = margin(t = 10, r = 0, b = 0, l = 0),family = "Times New Roman",size="14"),
   axis.title.y = element_text(margin = margin(t = 10, r = 15, b = 0, l = 0),family = "Times New Roman",size="14"),
          aspect.ratio = 0.28,
           legend.position = "top",
          #axis.title.y = element_blank(),  # 移除默认 y 轴标题
         axis.title = element_text(size = 12),  # 轴标题样式
         axis.text = element_text(size = 12),  # 轴刻度标签样式
         panel.grid.major.y = element_line(size = 0.5, linetype = 'solid', color = "gray"), # 开启y轴主网格线
     axis.ticks = element_line(size = 0.5), #设置刻度线粗细与颜色
     axis.ticks.length = unit(2.5, "mm")) # 设置刻度线的长度 


print(p)
