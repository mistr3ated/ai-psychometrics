

# Import the CSV file
df <- read.csv("plots.csv")

# View the first few rows
head(df)



# Load libraries
library(tidyverse)

# Import the CSV file
df <- read_csv("plots.csv")

# Reshape data to long format (avoid duplicate name 'Foundation')
df_long <- df %>%
  pivot_longer(cols = c(`Care/Harm`, `Fairness/Cheating`, `Loyalty/Betrayal`, 
                        `Authority/Subversion`, `Sanctity/Degradation`, `Liberty/Oppression`),
               names_to = "Dimension",
               values_to = "Score")

# Create faceted density plots
ggplot(df_long, aes(x = Score, fill = Dimension)) +
  geom_density(alpha = 0.6) +
  facet_wrap(~ Dimension, scales = "free") +
  labs(title = "Density Plots of Moral Foundations",
       x = "Score", y = "Density") +
  theme_minimal()












# Load libraries
library(tidyverse)

# Import the data
df <- read_csv("plots.csv")

# Reshape to long format
df_long <- df %>%
  pivot_longer(cols = c(`Care/Harm`, `Fairness/Cheating`, `Loyalty/Betrayal`, 
                        `Authority/Subversion`, `Sanctity/Degradation`, `Liberty/Oppression`),
               names_to = "Dimension",
               values_to = "Score")

# Plot density, grouped by Foundation (item factor) and colored by Dimension (score type)
ggplot(df_long, aes(x = Score, fill = Dimension)) +
  geom_density(alpha = 0.5) +
  facet_wrap(~ Foundation) +
  labs(title = "Density of Moral Foundation Scores by Item Foundation",
       x = "Score", y = "Density") +
  theme_minimal()


##### this is it

library(tidyverse)

# Import the data
df <- read_csv("plots.csv")

# Reshape to long format
df_long <- df %>%
  pivot_longer(cols = c(`Care/Harm`, `Fairness/Cheating`, `Loyalty/Betrayal`, 
                        `Authority/Subversion`, `Sanctity/Degradation`, `Liberty/Oppression`),
               names_to = "Dimension",
               values_to = "Score")

# Create improved density plot
p <- ggplot(df_long, aes(x = Score, fill = Dimension)) +
  geom_density(alpha = 0.7) +
  facet_wrap(~ Foundation, switch = "x", ncol = 3) +  # switch puts facet titles at bottom
  scale_fill_brewer(palette = "Set1") +
  labs(title = "Density of Moral Foundation Scores by Item Foundation",
       x = "Score", y = "Density") +
  theme_minimal(base_size = 14) +
  theme(
    legend.position = "bottom",
    axis.text.x = element_text(size = 12),
    axis.title.x = element_text(size = 14),
    axis.ticks.x = element_line(),
    strip.placement = "outside",  # ensures facet labels are cleanly outside
    strip.text = element_text(size = 13, face = "bold"),
    panel.spacing = unit(1, "lines")  # improves spacing between panels
  )

# Save the plot
ggsave("moral_foundation_density_plot_1.png", plot = p, width = 12, height = 8, dpi = 300)




#####

library(corrplot)
library(RColorBrewer)


######################

p <- ggplot(df_long, aes(x = Score, fill = Dimension)) +
  geom_density(alpha = 0.7) +
  facet_wrap(~ Foundation, ncol = 3, switch = "x", scales = "free_x") +
  scale_x_continuous(limits = c(-.1, .8),
                     expand = expansion(mult = c(0, 0))) +
  scale_fill_brewer(palette = "Set1") +
  labs(title = "Density of Moral Foundation Scores by Item Foundation",
       x = "Score", y = "Density") +
  theme_minimal(base_size = 14) +
  theme(
    plot.background = element_rect(fill = "white", color = NA),
    legend.position = "bottom",
    axis.text.x = element_text(size = 12),
    axis.title.x = element_text(size = 14),
    axis.ticks.x = element_line(),
    strip.text = element_text(size = 13, face = "bold"),
    panel.spacing = unit(1, "lines"),
    strip.placement = "outside"
  )

ggsave("moral_foundation_density_plot2.png", plot = p, width = 12, height = 8, dpi = 300)
