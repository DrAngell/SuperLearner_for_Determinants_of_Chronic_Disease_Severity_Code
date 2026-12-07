#### Load needed packages ####

## code for install ##
packages <- c("data.table","tidyverse","skimr","here","remotes",
              "SuperLearner","glmnet","ranger","origami","caret", "ROCR",
              "gtsummary", "expss", "dplyr", "tidyr", "broom", "earth", "haven")

for (package in packages) {
  library(package, character.only=T)
}

#remotes::install_github("tlverse/sl3")

library(future)
options(future.globals.maxSize = +Inf)
library(sl3)
library(gt)
library(pROC)
library(kernlab)
library(e1071)
library(ggplot2)
library(xgboost)
library(randomForestExplainer)
library(Rsolnp)
library(arm)
library(stringr)


#### Read in SAS dataset ####
data <- read_sas("C:\\Users\\katie\\Desktop\\Katie\\PostDoc\\Chronic Disease Cohort\\restrictdata.sas7bdat")

### Set the seed ###
set.seed(112358)


### Set Outcomes and Predictors ###
outcome <- "Total_FIQR"
covars <- c("Sex_Num", "Age", "Smoker", "AlcoholUse", "Hpt_0", "Hpt_1", 
            "Hpt_2", "HPT_Result", "IGM_Tot", "IGG_Tot", "LymeDisease",
            "WBC",	"RBC", "HGB", "HCT", "MCV", "MCH", "MCHC", "RDW", 
            "PLT", "MPV", "NE_Ratio", "LY_Ratio", "MO_Ratio", "EO_Ratio", 
            "BA_Ratio", "NE", "LY", "MO", "EO", "BA", "NRBC_Ratio", "NRBC", 
            "PLR", "NLR", "SII", "TickBite", "TickBite_Rash", "Group_Cat"
           )


### Make SL3 Task ###
task <- make_sl3_Task(
  data = data,
  covariates = covars,
  outcome = outcome,
  drop_missing_outcome = TRUE
)


#sl3_list_learners("continuous") 

### Make Learner Library ###

## Mean Learner
lrnr_mean <- make_learner(Lrnr_mean)

## Bayes GLM Learner
### Does not automatically capture interaction
lrnr_Bayesglm <- make_learner(Lrnr_bayesglm)

## Define SVM with radial kernel
### SVM - Automatic interaction capture
lrnr_svm <- make_learner(
  Lrnr_svm,
  type = "eps-regression",
  kernel = "radial",
  cost = 1,
  scale = TRUE
)


## earth (multivariate adaptive regression splines) learner
### MARS - Automatic Interaction Capture
lrnr_earth <- make_learner(Lrnr_earth)
#defaults: GCV penalty per knot = 3, degree (max degree of interactions) = 2,

## ranger learner
### Random Forest - automatic interaction capture
grid_params1 <- list(num.trees = c(250, 500, 1000),
                     mtry = c(2,3,4),
                     min.node.size = c(25,50,100))
grid <- expand.grid(grid_params1, KEEP.OUT.ATTRS = FALSE)
lrnr_ranger <- vector("list", length = nrow(grid))
for(i in 1:nrow(grid))
  
lrnr_ranger <- lapply(seq_len(nrow(grid)), function(i) {
  make_learner(
    Lrnr_ranger,
    num.trees = grid$num.trees[i],
    mtry = grid$mtry[i],
    min.node.size = grid$min.node.size[i]
  )
})

## glmnet learner
### LASSO - Does not automatically capture interaction
grid_params2 <- seq(0, 1, by = 0.25)
lrnr_glmnet <- lapply(grid_params2, function(a) {
  make_learner(Lrnr_glmnet, alpha = a)
})

## xgboost learner
### Gradient boosting - automatic interaction capture
grid_params3 <- list(max_depth = c(2, 4, 6, 8),
                     eta = c(0.01, 0.1, 0.3))
grid1 <- expand.grid(grid_params3, KEEP.OUT.ATTRS = FALSE)
lrnr_xgboost <- vector("list", length = nrow(grid1))
for(i in 1:nrow(grid1)){
  lrnr_xgboost[[i]] <- make_learner(Lrnr_xgboost, max_depth=grid1[i,]$max_depth, eta=grid1[i,]$eta)
}



### Make Learner Stack ####
stack <- make_learner(
  Stack,
  learners = c(
    list(
      lrnr_bayesglm,
      lrnr_svm,
      lrnr_earth
    ),
    lrnr_glmnet,
    lrnr_ranger,
    lrnr_xgboost
  )
)

stack_fit <- stack$train(task)
warnings()
stack_preds <- stack_fit$predict()
head(stack_preds)



#Define a new Lrnr_cv object based on previously defined stack and train it 
#and generate predictions on the validation set:
cv_stack <- Lrnr_cv$new(stack)
cv_fit <- cv_stack$train(task)
cv_preds <- cv_fit$predict()

#Estimate cross-validated risk values:
risks <- cv_fit$cv_risk(loss_squared_error)
print(risks)


##### SUPER LEARNER ALGORITHM #####
### Combines Pipeline, Stack and cross validation ###
### Fits a "Meta Learner" ###

metalearner <- make_learner(Lrnr_nnls)
cv_task <- cv_fit$chain()
ml_fit <- metalearner$train(cv_task)

sl <- Lrnr_sl$new(learners = stack,
                  metalearner = metalearner)
sl_fit <- sl$train(task)
sl_fit
#SL outcome predictions for each subject
lrnr_sl_preds <- sl_fit$predict()
head(lrnr_sl_preds)
summary(lrnr_sl_preds) #Should be close ish to distribution of outcome in dataset



##### Get Variable Importance (VIMP) Scores #####

vimp_results <- list()

# original predictions (no permutation)
preds_orig <- sl_fit$predict(task)

# original MSE
mse_orig <- mean((data$Total_FIQR - preds_orig)^2, na.rm = TRUE)

# loop over covariates
for (v in covars) {
  message("Permuting: ", v)
  
  # copy data
  data_perm <- data
  
  # permute covariate
  data_perm[[v]] <- sample(data_perm[[v]])
  
  # remake task
  task_perm <- make_sl3_Task(
    data = data_perm,
    covariates = covars,
    outcome = "Total_FIQR",
    outcome_type = "continuous",
    drop_missing_outcome = TRUE
  )
  
  # predictions with permuted variable
  preds_perm <- sl_fit$predict(task_perm)
  
  # permuted MSE
  mse_perm <- mean((data_perm$Total_FIQR - preds_perm)^2, na.rm = TRUE)
  
  # importance = increase in MSE
  vimp_results[[v]] <- mse_perm - mse_orig
}

# convert to data.frame
vimp_df <- data.frame(
  variable = names(vimp_results),
  importance = unlist(vimp_results)
)
vimp_df <- vimp_df[vimp_df$variable != "Group_Cat", ]

# order by importance
vimp_df <- vimp_df[order(-vimp_df$importance), ]

print(vimp_df)


###### Graph for Variable Importance ######

# To reverse order in plot (so top is at the top)
vimp_df$variable <- factor(vimp_df$variable, levels = rev(vimp_df$variable))

# Create the forest plot
ggplot(vimp_df, aes(x = importance, y = reorder(variable, importance))) +
  
  # Point estimate
  geom_point(size = 3, color = "steelblue") +
  
  # Vertical reference line
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50") +
  
  # Make names pretty
  scale_y_discrete(labels = c(
    "HPT_Result" = "Haptoglobin Concentration",
    "IGG_Tot" = "Total IgG Bands", 
    "NE_Ratio" = "NE Ratio",
    "IGM_Tot" = "Total IgM Bands",
    "EO_Ratio" = "EO Ratio",
    "BA_Ratio" = "BA Ratio",
    "MO_Ratio" = "MO Ratio",
    "LY_Ratio" = "LY Ratio",
    "NRBC_Ratio" = "NRBC Ratio", 
    "Sex_Num" = "Sex",
    "Smoker" = "Smoking Status",
    "AlcoholUse" = "Alcohol Use", 
    "Hpt_0" = "Haptoglobin 1-1 Phenotype",
    "Hpt_1" = "Haptoglobin 1-2 Phenotype",
    "Hpt_2" = "Haptoglobin 2-2 Phenotype",    
    "LymeDisease" = "History of Lyme Disease",
    "TickBite" = "History of Tick Bite",
    "TickBite_Rash" = "History of Tick Bite w/Rash"
  )) +
  
  # Labels and theme
  theme_minimal() +
  labs(
    x = NULL, 
    y = NULL, 
    title = "Supplementary Figure 2: Continuous Outcome\nSuperLearner Variable Importance Scores"
  ) +
  theme(
    axis.text.y = element_text(size = 10),
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    plot.title.position = "plot"
  )

###### Export to PDF ######
#ggsave("VIMPPlot_FIQR_Continuous.pdf", width = 6, height = 10)



##### Model Fit Characteristics #####

# true outcomes
true_y <- data$Total_FIQR  

# get all CV predictions (stack only)
cv_preds_all <- cv_fit$predict()

# function to compute regression metrics
get_metrics <- function(y_true, y_pred) {
  mse <- mean((y_true - y_pred)^2, na.rm = TRUE)
  rmse <- sqrt(mse)
  mae <- mean(abs(y_true - y_pred), na.rm = TRUE)
  r2 <- 1 - sum((y_true - y_pred)^2, na.rm = TRUE) /
    sum((y_true - mean(y_true, na.rm = TRUE))^2, na.rm = TRUE)
  
  data.frame(
    RMSE = rmse,
    MAE = mae,
    R2 = r2
  )
}

# evaluate each base learner
perf_list <- lapply(colnames(cv_preds_all), function(model_name) {
  preds <- cv_preds_all[[model_name]]
  metrics <- get_metrics(true_y, preds)
  metrics$Model <- model_name
  metrics
})

# combine results
perf_df <- do.call(rbind, perf_list)

# Super Learner CV-style predictions
sl_preds <- sl_fit$predict(task)

sl_metrics <- get_metrics(true_y, sl_preds)
sl_metrics$Model <- "SuperLearner"

# combine with base learners
perf_df <- rbind(perf_df, sl_metrics)

# meta-learner weights
sl_weights <- sl_fit$coefficients
sl_weights_df <- data.frame(
  Model = names(sl_weights),
  Weight = as.numeric(sl_weights)
)

# merge weights
perf_df <- merge(perf_df, sl_weights_df, by = "Model", all.x = TRUE)

# assign SL weight = 1 for clarity
perf_df$Weight[perf_df$Model == "SuperLearner"] <- 1

# order by RMSE (lower is better)
perf_df <- perf_df[order(perf_df$RMSE), ]

### This gives the model 
print(perf_df)


###### Mean Model Fit by Learner ######

perf_df %>%
  mutate(
    family = case_when(
      Model == "SuperLearner" ~ "SuperLearner",
      grepl("^Lrnr_ranger", Model) ~ "ranger",
      grepl("^Lrnr_glmnet", Model) ~ "glmnet",
      grepl("^Lrnr_xgboost", Model) ~ "xgboost",
      grepl("^Lrnr_earth", Model) ~ "earth",
      grepl("^Lrnr_svm", Model) ~ "svm",
      grepl("^Lrnr_bayesglm", Model) ~ "bayesglm",
      grepl("^Lrnr_mean", Model) ~ "mean",
      TRUE ~ "other"
    )
  ) %>%
  group_by(family) %>%
  summarise(total_RMSE = mean(RMSE), total_MAE = mean(MAE), 
            total_R2 = mean(R2), total_weight = sum(Weight), 
            .groups = "drop") %>%
  arrange(desc(total_weight))


##### Make Plots for Paper #####
# The Dashed Line is Perfect Prediction #
# We hope all dots fall on this line    #

# Super Learner predictions
sl_preds <- sl_fit$predict(task)

# build plotting data frame
plot_df <- data.frame(
  Observed = data$Total_FIQR,
  Predicted = sl_preds
)

# Calculate the Quantiles (25%, 50%, 75%)
x_quantiles <- quantile(plot_df$Observed, probs = c(0.25, 0.50, 0.75), na.rm = TRUE)
y_quantiles <- quantile(plot_df$Predicted, probs = c(0.25, 0.50, 0.75), na.rm = TRUE)

# observed vs predicted plot
ggplot(plot_df, aes(x = Observed, y = Predicted)) +
  
  # Pass a local data frame to the vline layer
  geom_vline(data = data.frame(x = x_quantiles, LineType = "Quantiles"), 
             aes(xintercept = x, color = LineType, linetype = LineType), 
             linewidth = 0.5, key_glyph = "path") +
  
  # Pass a local data frame to the hline layer
  geom_hline(data = data.frame(y = y_quantiles, LineType = "Quantiles"), 
             aes(yintercept = y, color = LineType, linetype = LineType), 
             linewidth = 0.5, key_glyph = "path") +
  
  geom_point(alpha = 0.5, color = "steelblue") +
  
  # Line of best fit (Actual relationship)
  geom_smooth(aes(color = "Actual Relationship", linetype = "Actual Relationship"), 
              method = "lm", se = FALSE, key_glyph = "path") +
  
  # Perfect agreement line (y = x)
  geom_abline(aes(intercept = 0, slope = 1, color = "Perfect Agreement", linetype = "Perfect Agreement"), 
              key_glyph = "path") +
  
  theme_minimal() +
  
  # Updated Color Scale (Matches the "LineType" strings)
  scale_color_manual(
    name = "Reference Lines:",
    values = c(
      "Perfect Agreement" = "gray40", 
      "Actual Relationship" = "indianred",
      "Quantiles" = "gray80"
    )
  ) +
  
  # Updated Linetype Scale
  scale_linetype_manual(
    name = "Reference Lines:",
    values = c(
      "Perfect Agreement" = "dashed", 
      "Actual Relationship" = "dotted",
      "Quantiles" = "solid"
    )
  ) +
  
  # Keep the legend background clean
  guides(
    color = guide_legend(override.aes = list(fill = NA)),
    linetype = guide_legend(override.aes = list(fill = NA))
  ) +
  
  labs(
    title = "Supplementary Figure 1: Observed Versus Predicted SIQR Scores",
    x = "Observed SIQR",
    y = "Predicted SIQR"
  ) +
  theme(
    plot.title = element_text(hjust = 0.5, face = "bold"),
    legend.position = "bottom",
    legend.key.width = unit(1.5, "cm"),
    
    # Remove default background gridlines
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank()
  )

###### Export to PDF ######
#ggsave("ObsVPred_SFigure1.pdf", width = 8, height = 6)



###### Extract Important Interactions ######
# From lrnr_ranger #

top_vars <- vimp_df$variable[1:15]

ranger_fit_restricted <- ranger(
  formula = as.formula(
    paste("Total_FIQR ~", paste(top_vars, collapse = "+"))
  ),
  data = data,
  num.trees = 500,
  importance = "permutation",
  probability = FALSE
)

interactions <- min_depth_interactions(ranger_fit_restricted)

# Order by strength
interactions <- interactions[order(interactions$mean_min_depth), ]

# Create undirected pair ID
interactions$pair_id <- apply(
  interactions[, c("variable", "root_variable")], 
  1, 
  function(x) paste(sort(x), collapse = "__")
)

# Keep only first occurrence of each undirected pair
interactions_unique <- interactions[!duplicated(interactions$pair_id), ]

# Take the top 10 unique interactions
top_unique_interactions <- head(interactions_unique, 10)

top_unique_interactions


######## Make a cute Interaction heatmap ##########


# Extract ALL directed interaction rows for top 10 variables 
# (Instead of using the filtered top_unique_interactions, map the full grid)
heatmap_data <- interactions[interactions$variable %in% top_vars & 
                               interactions$root_variable %in% top_vars, ]

# Factor the variables so the row/column order matches VIMP ranking
heatmap_data$variable <- factor(heatmap_data$variable, levels = top_vars)
heatmap_data$root_variable <- factor(heatmap_data$root_variable, levels = top_vars)

  # Change variable names to pretty names
  custom_labels <- c(
    "IGM_Tot" = "Total IgM Bands",
    "IGG_Tot" = "Total IgG Bands", 
    "HPT_Result" = "Haptoglobin Concentration",
    "EO_Ratio" = "EO Ratio",
    "NE_Ratio" = "NE Ratio"
  )

# Create the ggplot heatmap
interaction_heatmap <- ggplot(heatmap_data, aes(x = variable, y = root_variable, fill = mean_min_depth)) +
  geom_tile(color = "white", size = 0.2) +
  
  scale_x_discrete(labels = custom_labels) +
  scale_y_discrete(labels = custom_labels) +  
  
  # Rich Navy Blue for low/strong depth, fading to soft Ice Blue for high/weak depth
  scale_fill_gradient(
    low = "#0A2540",   # Dark Navy
    high = "#E6F0FA",  # Light Ice-Blue
    name = "Mean Minimal\nDepth"
  ) + 
  labs(
    title = "Supplementary Figue 3: Continuous Outcome Random Forest Variable Interactions",
    x = "Target Variable",
    y = "Root Variable"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1, face = "bold"),
    axis.text.y = element_text(face = "bold"),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold", size = 14),
    legend.position = "right"
  ) +
  # Restricted labels to 1 decimal place
  geom_text(
    aes(label = round(mean_min_depth, 1),
        color = mean_min_depth > median(mean_min_depth)),
    size = 3, 
    fontface = "bold",
    show.legend = FALSE
  ) +
  scale_color_manual(values = c("TRUE" = "#0A2540", "FALSE" = "white"))

# Print plot
print(interaction_heatmap)

# Save to PDF
#ggsave("Cont_interaction_heatmap.pdf", plot = interaction_heatmap, width = 8, height = 7, dpi = 300)



################################################################
#############      FIT WITH BINOMIAL OUTCOMES      ############# 
################################################################

#### Read in SAS dataset ####
data <- read_sas("C:\\Users\\katie\\Desktop\\Katie\\PostDoc\\Chronic Disease Cohort\\restrictdata.sas7bdat")

### Set the seed ###
set.seed(112358)


### Set Outcomes and Predictors ###
outcome <- "FIQR_Severe"
covars <- c("Sex_Num", "Age", "Smoker", "AlcoholUse", "Hpt_0", "Hpt_1", 
             "Hpt_2", "HPT_Result", "IGM_Tot", "IGG_Tot", "LymeDisease",
             "WBC",	"RBC", "HGB", "HCT", "MCV", "MCH", "MCHC", "RDW", 
             "PLT", "MPV", "NE_Ratio", "LY_Ratio", "MO_Ratio", "EO_Ratio", 
             "BA_Ratio", "NE", "LY", "MO", "EO", "BA", "NRBC_Ratio", "NRBC", 
             "PLR", "NLR", "SII", "TickBite", "TickBite_Rash", "Group_Cat"
)


### Make SL3 Task ###
task <- make_sl3_Task(
  data = data,
  covariates = covars,
  outcome = outcome,
  drop_missing_outcome = TRUE
)


#sl3_list_learners("binomial") 

### Make Learner Library ###

## Mean Learner
# Originally included as a check, but excluded from stack for over simplicity #
lrnr_mean <- make_learner(Lrnr_mean)

## Bayes GLM Learner
### Bayesian generalized linear model
lrnr_bayesglm <- make_learner(Lrnr_bayesglm)

## Define SVM with radial kernel
### SVM - Automatic interaction capture
lrnr_svm <- make_learner(
  Lrnr_svm,
  type = "C-classification",
  kernel = "radial",
  cost = 1,
  scale = TRUE,
  probability = TRUE
)


## earth (multivariate adaptive regression splines) learner
### MARS - Automatic Interaction Capture
lrnr_earth <- make_learner(Lrnr_earth)
#defaults: GCV penalty per knot = 3, degree (max degree of interactions) = 2,

## ranger learner
### Random Forest - automatic interaction capture
grid_params1 <- list(num.trees = c(250, 500, 1000),
                     mtry = c(2,3,4),
                     min.node.size = c(5,10,20))
grid <- expand.grid(grid_params1, KEEP.OUT.ATTRS = FALSE)

lrnr_ranger <- lapply(seq_len(nrow(grid)), function(i) {
  make_learner(
    Lrnr_ranger,
    num.trees = grid$num.trees[i],
    mtry = grid$mtry[i],
    min.node.size = grid$min.node.size[i],
    classification = TRUE,
    probability = TRUE
  )
})

## glmnet learner
### LASSO - Does not automatically capture interaction
grid_params2 <- seq(0, 1, by = 0.25)
lrnr_glmnet <- lapply(grid_params2, function(a) {
  make_learner(Lrnr_glmnet, alpha = a, family = "binomial", maxit = 1000000)
})

## xgboost learner
### Gradient boosting - automatic interaction capture
grid_params3 <- list(max_depth = c(2, 4, 6, 8),
                     eta = c(0.01, 0.1, 0.3))
grid1 <- expand.grid(grid_params3, KEEP.OUT.ATTRS = FALSE)
lrnr_xgboost <- lapply(seq_len(nrow(grid1)), function(i) {
  make_learner(
    Lrnr_xgboost,
    max_depth = grid1$max_depth[i],
    eta = grid1$eta[i],
    objective = "binary:logistic",
    eval_metric = "logloss"
  )
})


### Make Learner Stack ####
stack <- make_learner(
  Stack,
  learners = c(
    list(
      lrnr_bayesglm,
      lrnr_svm,
      lrnr_earth
    ),
    lrnr_glmnet,
    lrnr_ranger,
    lrnr_xgboost
  )
)

stack_fit <- stack$train(task)
warnings()
stack_preds <- stack_fit$predict()
head(stack_preds)


#Define a new Lrnr_cv object based on previously defined stack and train it 
#and generate predictions on the validation set:
cv_stack <- Lrnr_cv$new(stack)
cv_fit <- cv_stack$train(task)
warnings()

#Estimate cross-validated risk values:
risks <- cv_fit$cv_risk(loss_squared_error)
print(risks)


##### SUPER LEARNER ALGORITHM #####
### Combines Pipeline, Stack and cross validation ###
### Fits a "Meta Learner" ###

cv_task <- cv_fit$chain()
ml_fit <- metalearner$train(cv_task)

sl <- Lrnr_sl$new(learners = stack,
                  metalearner = make_learner(Lrnr_solnp))
sl_fit <- sl$train(task)
sl_fit
#SL outcome predictions for each subject
lrnr_sl_preds <- sl_fit$predict()
head(lrnr_sl_preds)
summary(lrnr_sl_preds) #Mean should be close to % with outcome in the sample


preds2 <- data %>%
  mutate(
    lrnr_sl_preds = lrnr_sl_preds,
    FIQRclass = if_else(lrnr_sl_preds >= 0.256, "FIQR Pred High", "FIQR Pred Low"),
    FIQRref = factor(FIQR_Severe, levels = c(0, 1),
                       labels = c("FIQR Ref Low", "FIQR Ref High"))
  )

# Confusion table
table(preds2$FIQRref, preds2$FIQRclass)


##### Get Variable Importance (VIMP) Scores #####

vimp_results <- list()

# original predictions (no permutation)
preds_orig <- sl_fit$predict(task)

# original MSE
mse_orig <- mean((data$FIQR_Severe - preds_orig)^2, na.rm = TRUE)

# loop over covariates
for (v in covars) {
  message("Permuting: ", v)
  
  # copy data
  data_perm <- data
  
  # permute covariate
  data_perm[[v]] <- sample(data_perm[[v]])
  
  # remake task
  task_perm <- make_sl3_Task(
    data = data_perm,
    covariates = covars,
    outcome = "FIQR_Severe",
    outcome_type = "binomial",
    drop_missing_outcome = TRUE
  )
  
  # predictions with permuted variable
  preds_perm <- sl_fit$predict(task_perm)
  
  # permuted MSE
  mse_perm <- mean((data_perm$FIQR_Severe - preds_perm)^2, na.rm = TRUE)
  
  # importance = increase in MSE
  vimp_results[[v]] <- mse_perm - mse_orig
}

# convert to data.frame
vimp_df <- data.frame(
  variable = names(vimp_results),
  importance = unlist(vimp_results)
)
vimp_df <- vimp_df[vimp_df$variable != "Group_Cat", ]

# order by importance
vimp_df <- vimp_df[order(-vimp_df$importance), ]

print(vimp_df)


###### Graph for Variable Importance ######

# To reverse order in plot (so top is at the top)
vimp_df$variable <- factor(vimp_df$variable, levels = rev(vimp_df$variable))

# Create the forest plot
ggplot(vimp_df, aes(x = importance, y = reorder(variable, importance))) +
  
  # Point estimate
  geom_point(size = 3, color = "steelblue") +
  
  # Vertical reference line
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50") +
  
  # Make names display worthy
  scale_y_discrete(labels = c(
    "IGG_Tot" = "Total IgG Bands", 
    "HPT_Result" = "Haptoglobin Concentration",
    "TickBite" = "History of Tick Bite",
    "NRBC_Ratio" = "NRBC Ratio", 
    "NE_Ratio" = "NE Ratio",
    "MO_Ratio" = "MO Ratio",
    "IGM_Tot" = "Total IgM Bands", 
    "TickBite_Rash" = "History of Tick Bite w/Rash",
    "EO_Ratio" = "EO Ratio",
    "AlcoholUse" = "Alcohol Use", 
    "BA_Ratio" = "BA Ratio",
    "LY_Ratio" = "LY Ratio",
    "Hpt_0" = "Haptoglobin 1-1 Phenotype",
    "Hpt_1" = "Haptoglobin 1-2 Phenotype",
    "Hpt_2" = "Haptoglobin 2-2 Phenotype",
    "LymeDisease" = "History of Lyme Disease",
    "Sex_Num" = "Sex",
    "Smoker" = "Smoking Status"
  )) +
  
  # Labels and theme
  theme_minimal() +
  labs(
    x = NULL, 
    y = NULL, 
    title = "Figure 1: SuperLearner Variable Importance Scores"
  ) +
  theme(
    axis.text.y = element_text(size = 10),
    plot.title = element_text(size = 14, face = "bold", hjust = 0.5),
    plot.title.position = "plot"
  )

###### Export to PDF ######
#ggsave("VIMPPlot_Figure1.pdf", width = 6, height = 10)




##### Model Fit Characteristics #####

# true outcomes
true_y <- data$FIQR_Severe

# get all CV predictions (stack only) and convert data.table to data.frame
cv_preds_all <- cv_fit$predict()
cv_preds_df <- as.data.frame(cv_preds_all, check.names = FALSE)

# cross-validated validation-fold predictions for Super Learner
sl_oof_check <- as.numeric(sl_fit$predict_fold(task, fold_number = "validation"))

# classification threshold
threshold <- 0.256

# function to compute binomial metrics + 95% CIs for AUC, Accuracy, Sensitivity, Specificity
get_metrics_ci <- function(y_true, y_pred, threshold = 0.256, conf.level = 0.95) {
  keep <- !is.na(y_true) & !is.na(y_pred)
  y_true <- y_true[keep]
  y_pred <- y_pred[keep]
  
  # guard against extreme probabilities
  eps <- 1e-6
  y_pred <- pmin(pmax(y_pred, eps), 1 - eps)
  
  # predicted classes
  y_class <- ifelse(y_pred >= threshold, 1, 0)
  
  # confusion matrix (high severity = "1" as positive class)
  cm <- caret::confusionMatrix(
    data = factor(y_class, levels = c(1, 0)),
    reference = factor(y_true, levels = c(1, 0)),
    positive = "1"
  )
  
  roc_obj <- pROC::roc(
    response = factor(y_true, levels = c(0, 1)),
    predictor = y_pred,
    levels = c("0", "1"),
    direction = "<",
    quiet = TRUE
  )
  
  # DeLong 95% CI for AUC
  auc_ci <- as.numeric(pROC::ci.auc(roc_obj, conf.level = conf.level, method = "delong"))
  
  # Exact binomial (Clopper-Pearson) 95% CIs for accuracy, sensitivity, and specificity
  acc_ci  <- stats::binom.test(sum(y_class == y_true), length(y_true), conf.level = conf.level)$conf.int
  sens_ci <- stats::binom.test(sum(y_class == 1 & y_true == 1), sum(y_true == 1), conf.level = conf.level)$conf.int
  spec_ci <- stats::binom.test(sum(y_class == 0 & y_true == 0), sum(y_true == 0), conf.level = conf.level)$conf.int
  
  data.frame(
    LogLoss = -mean(y_true * log(y_pred) + (1 - y_true) * log(1 - y_pred), na.rm = TRUE),
    Brier = mean((y_true - y_pred)^2, na.rm = TRUE),
    AUC = auc_ci[2],
    AUC_LCL = auc_ci[1],
    AUC_UCL = auc_ci[3],
    Accuracy = unname(cm$overall["Accuracy"]),
    Acc_LCL = acc_ci[1],
    Acc_UCL = acc_ci[2],
    Sensitivity = unname(cm$byClass["Sensitivity"]),
    Sens_LCL = sens_ci[1],
    Sens_UCL = sens_ci[2],
    Specificity = unname(cm$byClass["Specificity"]),
    Spec_LCL = spec_ci[1],
    Spec_UCL = spec_ci[2]
  )
}

# map each candidate model name to its family
model_names <- colnames(cv_preds_df)
family_map <- case_when(
  grepl("^Lrnr_ranger", model_names) ~ "ranger",
  grepl("^Lrnr_glmnet", model_names) ~ "glmnet",
  grepl("^Lrnr_xgboost", model_names) ~ "xgboost",
  grepl("^Lrnr_earth", model_names) ~ "earth",
  grepl("^Lrnr_svm", model_names) ~ "svm",
  grepl("^Lrnr_bayesglm", model_names) ~ "bayesglm",
  grepl("^Lrnr_mean", model_names) ~ "mean",
  TRUE ~ "other"
)

# meta-learner weights by family
sl_weights <- sl_fit$coefficients
sl_weights_df <- data.frame(
  Model = names(sl_weights),
  Weight = as.numeric(sl_weights),
  stringsAsFactors = FALSE
) %>%
  mutate(
    family = case_when(
      grepl("^Lrnr_ranger", Model) ~ "ranger",
      grepl("^Lrnr_glmnet", Model) ~ "glmnet",
      grepl("^Lrnr_xgboost", Model) ~ "xgboost",
      grepl("^Lrnr_earth", Model) ~ "earth",
      grepl("^Lrnr_svm", Model) ~ "svm",
      grepl("^Lrnr_bayesglm", Model) ~ "bayesglm",
      grepl("^Lrnr_mean", Model) ~ "mean",
      TRUE ~ "other"
    )
  )

family_weight_df <- sl_weights_df %>%
  group_by(family) %>%
  summarise(total_weight = sum(Weight), .groups = "drop")

# compute metrics + CIs for each candidate family (from mean CV probability across family learners)
fam_ci_list <- lapply(unique(family_map), function(fam) {
  cols <- model_names[family_map == fam]
  fam_preds <- rowMeans(as.matrix(cv_preds_df[, cols, drop = FALSE]), na.rm = TRUE)
  out <- get_metrics_ci(true_y, fam_preds, threshold = threshold)
  out$family <- fam
  out
})

fam_ci_df <- bind_rows(fam_ci_list) %>%
  left_join(family_weight_df, by = "family") %>%
  mutate(total_weight = coalesce(total_weight, 0))

# compute metrics + CIs for Super Learner (validation-fold check)
sl_fam_ci_df <- get_metrics_ci(true_y, sl_oof_check, threshold = threshold) %>%
  mutate(
    family = "SuperLearner",
    total_weight = 1
  )

# combined family summary table with 95% CIs
family_summary_ci_df <- bind_rows(sl_fam_ci_df, fam_ci_df) %>%
  dplyr::select(
    family, total_weight, LogLoss, Brier,
    AUC, AUC_LCL, AUC_UCL,
    Accuracy, Acc_LCL, Acc_UCL,
    Sensitivity, Sens_LCL, Sens_UCL,
    Specificity, Spec_LCL, Spec_UCL
  ) %>%
  arrange(desc(total_weight), LogLoss)

print(family_summary_ci_df)



##### Make Plots for Paper #####

###### Extract Important Interactions ######
# From lrnr_ranger #

top_vars <- vimp_df$variable[1:15]

ranger_fit_restricted <- ranger(
  formula = as.formula(
    paste("FIQR_Severe ~", paste(top_vars, collapse = "+"))
  ),
  data = data,
  num.trees = 500,
  importance = "permutation",
  probability = FALSE
)

interactions <- min_depth_interactions(ranger_fit_restricted)

# Order by strength
interactions <- interactions[order(interactions$mean_min_depth), ]

# Create undirected pair ID
interactions$pair_id <- apply(
  interactions[, c("variable", "root_variable")], 
  1, 
  function(x) paste(sort(x), collapse = "__")
)

# Keep only first occurrence of each undirected pair
interactions_unique <- interactions[!duplicated(interactions$pair_id), ]

# Take the top 10 unique interactions
top_unique_interactions <- head(interactions_unique, 10)

top_unique_interactions


######## Make a cute Interaction heatmap ##########

# Extract all directed interaction rows for top 10 variables 
# (Instead of using the filtered top_unique_interactions, map the full grid)
heatmap_data <- interactions[interactions$variable %in% top_vars & 
                               interactions$root_variable %in% top_vars, ]

# Factor the variables so the row/column order matches VIMP ranking
heatmap_data$variable <- factor(heatmap_data$variable, levels = top_vars)
heatmap_data$root_variable <- factor(heatmap_data$root_variable, levels = top_vars)

  # Change variable names to pretty names
  custom_labels <- c(
    "IGG_Tot" = "Total IgG Bands", 
    "HPT_Result" = "Haptoglobin Concentration",
    "TickBite" = "History of Tick Bite",
    "NRBC_Ratio" = "NRBC Ratio",
    "NE_Ratio" = "NE Ratio"
  )

# Create the ggplot heatmap
interaction_heatmap <- ggplot(heatmap_data, aes(x = variable, y = root_variable, fill = mean_min_depth)) +
  geom_tile(color = "white", size = 0.2) +
  
  scale_x_discrete(labels = custom_labels) +
  scale_y_discrete(labels = custom_labels) +  
  
  # Rich Navy Blue for low/strong depth, fading to soft Ice Blue for high/weak depth
  scale_fill_gradient(
    low = "#0A2540",   # Dark Navy
    high = "#E6F0FA",  # Light Ice-Blue
    name = "Mean Minimal\nDepth"
  ) + 
  labs(
    title = "Figure 2: Random Forest Variable Interactions",
    x = "Target Variable",
    y = "Root Variable"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    axis.text.x = element_text(angle = 45, vjust = 1, hjust = 1, face = "bold"),
    axis.text.y = element_text(face = "bold"),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold", size = 14),
    legend.position = "right"
  ) +
  # Restricte labels to 1 decimal place
  geom_text(
    aes(label = round(mean_min_depth, 1), 
        color = mean_min_depth > median(mean_min_depth)),
    size = 3, 
    fontface = "bold",
    show.legend = FALSE
  ) +
  scale_color_manual(values = c("TRUE" = "#0A2540", "FALSE" = "white"))

# Print plot
print(interaction_heatmap)

# Save to PDF
#ggsave("interaction_heatmap.pdf", plot = interaction_heatmap, width = 8, height = 7, dpi = 300)
