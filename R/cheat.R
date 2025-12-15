setwd("G:/workspace/soft_pacage/R")
# 加载必要的库
library(ggplot2)
library(readxl)
library(dplyr)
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
#data <- read.csv("./rank_line_exp.csv")
# mat <- as.matrix(read.csv("rank_hot_exp.csv", header = FALSE))

# row = c(2,4,6,8,10)
# colum = c(40,50,60,70,80)
# colnames(mat) <- c(2,4,6,8,10)
# rownames(mat) <- c(40,50,60,70,80)

set.seed(110)    #设置随机数种子
#创建示例数据
data <- matrix(rnorm(100,0,5),nrow = 10,ncol = 10)    #使用matrix()生成包含随机数的10*10矩阵
 
colnames(data) <- paste("col",1:10)
rownames(data) <- paste("row",1:10)
 
data_df <- as.data.frame(as.table(data))
colnames(data_df) <- c("Row","Column","Value")

#print(mat)
#print(data)
# 生成数据

# data_df <- as.data.frame(as.table(mat))

# colnames(data_df) <- c("Row","Column","Value")

#print(df2)
# 合并数据
#df_all <- bind_rows(df1,df2,df3)

color_gp = c("A" ="#1d52a1","B" ="#8985e4ff","C" ="#65c8cc","D" ="#72c15a","E" ="#f0e94b","F" ="#f3793b","G" ="#c6519f" )
labels_gp =c("A" = expression(Max), "B" = expression(Average), "C" = expression(Min),"D" = expression(SAGE),"E" = expression(BiGCN),"F" = expression(TIFA-GCL),"G" = expression(DFCSF))



p<-ggplot(data_df, aes(x = Row, y = Column, color = Value)) +
  geom_tile()+
  #geom_smooth(method = "loess", se = FALSE, color = "grey60", linetype = "dashed")+
  #geom_vline(xintercept = vlines, linetype = "dashed", color = "gray")+
  #geom_point(size = 2) +
  scale_fill_gradient(low = "blue",high = "red")+

  labs(title = "", y = "Acc(%)", x = "", color="") +
  theme_light()+
   theme(plot.title = element_text(hjust = 0, angle = 0, vjust = -0.5,margin = margin(t = 0, r = 0, b = 10, l = 0),family = "Times New Roman",size="16"),  # 左上角模拟y轴title
   axis.title.x = element_text(margin = margin(t = 10, r = 0, b = 0, l = 0),family = "Times New Roman",size="14"),
      axis.title.y = element_text(margin = margin(t = 10, r = 15, b = 0, l = 0),family = "Times New Roman",size="14"),
          aspect.ratio = 1.0,
           legend.position = "top",
         # axis.title.y = element_blank(),  # 移除默认 y 轴标题
         axis.title = element_text(size = 12),  # 轴标题样式
         axis.text = element_text(size = 12),  # 轴刻度标签样式
         panel.grid.major.y = element_line(size = 0.5, linetype = 'solid', color = "gray"), # 开启y轴主网格线
     axis.ticks = element_line(size = 0.5), #设置刻度线粗细与颜色
     axis.ticks.length = unit(2.5, "mm")) # 设置刻度线的长度 
  #theme_minimal()
#print(vlines)
# 绘制折线图
# p <- ggplot(df_all, aes(x = x, y = y,color=group)) +
#   geom_line(color = "blue", size = 1.2) +  # 使用蓝色线条，适当调整线条粗细
#   #geom_vline(xintercept = vlines, linetype = "dashed", color = "red")+
#   scale_x_continuous(name = "进度(%)", breaks = seq(0, 100, 20), labels = function(x) paste0(x, "%")) +
#   labs(title = "Time Series Plot of Random Values",  # 标题
#        x = "feature sort",  # X轴标签
#        y = "entropy")  # Y轴标签
 
  # theme_classic() +  # 使用经典主题
  # theme(plot.title = element_text(size = 16, face = "bold", hjust = 0.5),  # 标题样式
  #       axis.title = element_text(size = 14, face = "bold"),  # 轴标题样式
  #       axis.text = element_text(size = 12),  # 轴刻度标签样式
  #       legend.position = "none",  # 移除图例（如果不需要）
  #       panel.grid.major.y = element_line(size = 0.5, linetype = 'solid', color = "gray"), # 开启y轴主网格线
  #   axis.ticks = element_line(size = 0.5), #设置刻度线粗细与颜色
  #   axis.ticks.length = unit(1.5, "mm"),) # 设置刻度线的长度



# 保存为高分辨率图像
#ggsave("time_series_plot.png", plot = p, width = 8, height = 6, dpi = 300)
# 显示图像
print(p)
