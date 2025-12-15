setwd("G:/workspace/independ_exp/R")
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
set.seed(110)    #设置随机数种子
#创建示例数据
#data <- read.csv("./rank_line_exp.csv")
mat <- as.matrix(read.csv("rank_hot_exp_nohp.csv", header = FALSE))

row = c(2,4,6,8,10)
colum = c(40,50,60,70,80)
colnames(mat) <- c(2,4,6,8,10)
rownames(mat) <- c(40,50,60,70,80)

data_df <- as.data.frame(as.table(mat))

colnames(data_df) <- c("Row","Column","Value")
color_gp = c("A" ="#1d52a1","B" ="#8985e4","C" ="#65c8cc","D" ="#72c15a","E" ="#f0e94b","F" ="#f3793b","G" ="#c6519f" )
labels_gp =c("A" = expression(Max), "B" = expression(Average), "C" = expression(Min),"D" = expression(SAGE),"E" = expression(BiGCN),"F" = expression(TIFA-GCL),"G" = expression(DFCSF))

my_plot <- ggplot(data = data_df,aes(x = Row,y = Column,fill = Value)) + 
  geom_tile(color = "black", size = 0.5)+        #geom_tile()函数添加热力图矩形块
  #scale_fill_gradient(low = "#4575B4", high = "#D73027")+
  #scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B", midpoint = 84.7)
  scale_fill_gradient(low = "#F7FBFF", high = "#08306B")+
   labs(title = "Acc(%)", y = "", x = "", color="",fill=NULL) +
  theme_light()+
  theme(legend.position = "top")+    #legend 图例
  
   theme(plot.title = element_text(hjust = 0, angle = 0, vjust = -0.5,margin = margin(t = 10, r = 0, b = -40, l = 20),family = "Times New Roman",size="16"),  # 左上角模拟y轴title
   axis.title.x = element_text(margin = margin(t = 10, r = 0, b = 0, l = 0),family = "Times New Roman",size="14"),
      axis.title.y = element_text(margin = margin(t = 10, r = 15, b = 0, l = 0),family = "Times New Roman",size="14"),
          aspect.ratio = 1.0,
           legend.position = "top",
            legend.title = element_text(size = 14),   # 图例标题大小
            legend.text = element_text(size = 14),    # 图例项的文字大小
            legend.key.size = unit(1.0, "cm") ,         # 图例颜色块的大小
         # axis.title.y = element_blank(),  # 移除默认 y 轴标题
         axis.title = element_text(size = 16),  # 轴标题样式
         axis.text = element_text(size = 16),  # 轴刻度标签样式
         panel.grid.major.y = element_line(size = 0.5, linetype = 'solid', color = "gray"), # 开启y轴主网格线
     axis.ticks = element_line(size = 0.5), #设置刻度线粗细与颜色
     axis.ticks.length = unit(2.5, "mm")) # 设置刻度线的长度 

print(my_plot)