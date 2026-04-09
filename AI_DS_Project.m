%[text] ## **Implement Classifier ML Model to Detect Credit Card Frauds**
%[text] **Import data**
clc
clear
close
Dataset = readtable("creditcard.csv") %[output:03e1a599]
%%
%[text] Data Cleaning and Data Exploration
%[text] - View First Few Rows
%[text] - Number of Rows and Columns
%[text] - Column Names
%[text] -  Data Types of Each Column
%[text] - Check Missing Values
%[text] - Check Duplicate Rows
%[text] - Check Class Distribution
%[text] - Feature Scaling \
%displaying first few rows
disp("First few rows: "); %[output:6537df8b]
disp(head(Dataset)); %[output:34c8ea4e]
%%
%Number of rows and Columns
disp("Number of Rows and Columns: "); %[output:2ef32d5f]
disp(size (Dataset)); %[output:697c5e08]
%%
%Column Names
disp("Column Names: "); %[output:8d19c955]
disp(Dataset.Properties.VariableNames); %[output:167f1eff]
%%
%Datatypes of each column
disp("Datatypes of each columns: "); %[output:0cbb2fa5]
disp(summary(Dataset)); %[output:1b391773]
%%
% Check for missing values in the dataset
missingValues = sum(ismissing(Dataset));
disp('Missing values in each column:'); %[output:3f164526]
disp(missingValues); %[output:7279db01]
%%
% Check and Remove Duplicate Rows
disp("Checking and Removing Duplicate Rows..."); %[output:903eb701]
originalRows = size(Dataset, 1);
Dataset = unique(Dataset, 'rows');
newRows = size(Dataset, 1);
duplicatesRemoved = originalRows - newRows;
disp("Number of duplicate rows removed:"); %[output:445f3dc1]
disp(duplicatesRemoved); %[output:707b9e8e]
%%
% Check Class Distribution
disp("Class Distribution: "); %[output:94e7c12d]
tabulate(Dataset.Class);  %[output:37d2ca71]
%%
%Feature Scaling
% we scale only amount column because columns V1 - V28 are already scaled
% using PCA
disp("Mean of Amount:"); %[output:3cd06da0]
meanAmount = mean(Dataset.Amount);
disp(meanAmount); %[output:890a8c6a]
disp("Standard Deviation of Amount:"); %[output:6bc5656e]
stdAmount = std(Dataset.Amount);
disp(stdAmount); %[output:0a94b1d3]
% Standardize Amount column
Dataset.Amount = (Dataset.Amount - meanAmount) / stdAmount ;
disp("After scaling:"); %[output:61607fd9]
disp("New Mean:"); %[output:960385d1]
disp(mean(Dataset.Amount)); %[output:6e6c2891]
disp("New Standard Deviation:"); %[output:2ba5764a]
disp(std(Dataset.Amount)); %[output:5b631501]
%%
% Feature and Target Seperation
% Features (all columns except 'Class')
X = Dataset(:, Dataset.Properties.VariableNames ~= "Class");

% Target (only 'Class' column)
Y = Dataset.Class;
%%
% Handle Class Imbalance
% Separate fraud and normal transactions
fraudData = Dataset(Dataset.Class == 1, :);
normalData = Dataset(Dataset.Class == 0, :);
% Count number of fraud cases
numFraud = height(fraudData);
% Randomly select same number of normal cases
normalSample = normalData(randperm(height(normalData), numFraud), :);
% Combine both to create balanced dataset
balancedData = [fraudData; normalSample];
% Recreate features and target from balanced data
X = balancedData(:, balancedData.Properties.VariableNames ~= "Class");
Y = balancedData.Class;
%%
%[text] Model Building using Ensemble
cv = cvpartition(Y, 'HoldOut', 0.2);

X_train = X(training(cv), :);
Y_train = Y(training(cv));

X_test = X(test(cv), :);
Y_test = Y(test(cv));
treeModel = fitcensemble(X_train, Y_train);
% Make predictions
Y_pred = predict(treeModel, X_test);

%%
accuracy = sum(Y_pred == Y_test) / length(Y_test);

disp("Accuracy:"); %[output:29521ed8]
disp(accuracy); %[output:7d50576b]

disp("Confusion Matrix:"); %[output:13c30698]
confusionchart(Y_test, Y_pred); %[output:4d57a8a6]
%%
tp = sum((Y_pred == 1) & (Y_test == 1));
fp = sum((Y_pred == 1) & (Y_test == 0));
fn = sum((Y_pred == 0) & (Y_test == 1));


precision = tp / (tp + fp);
recall = tp / (tp + fn);

disp("Precision:"); %[output:77ab748c]
disp(precision); %[output:4fbb9376]

disp("Recall:"); %[output:19be4199]
disp(recall); %[output:3ce8b511]



%[appendix]{"version":"1.0"}
%---
%[metadata:view]
%   data: {"layout":"onright","rightPanelPercent":20.3}
%---
%[output:03e1a599]
%   data: {"dataType":"tabular","outputData":{"columnNames":["Time","V1","V2","V3","V4","V5","V6","V7","V8","V9","V10","V11","V12","V13","V14","V15","V16","V17","V18","V19","V20","V21","V22","V23","V24","V25","V26","V27","V28","Amount"],"columns":31,"dataTypes":["double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double","double"],"header":"284807×31 table","name":"Dataset","rows":284807,"type":"table","value":[["0","-1.3598","-0.0728","2.5363","1.3782","-0.3383","0.4624","0.2396","0.0987","0.3638","0.0908","-0.5516","-0.6178","-0.9914","-0.3112","1.4682","-0.4704","0.2080","0.0258","0.4040","0.2514","-0.0183","0.2778","-0.1105","0.0669","0.1285","-0.1891","0.1336","-0.0211","149.6200"],["0","1.1919","0.2662","0.1665","0.4482","0.0600","-0.0824","-0.0788","0.0851","-0.2554","-0.1670","1.6127","1.0652","0.4891","-0.1438","0.6356","0.4639","-0.1148","-0.1834","-0.1458","-0.0691","-0.2258","-0.6387","0.1013","-0.3398","0.1672","0.1259","-0.0090","0.0147","2.6900"],["1","-1.3584","-1.3402","1.7732","0.3798","-0.5032","1.8005","0.7915","0.2477","-1.5147","0.2076","0.6245","0.0661","0.7173","-0.1659","2.3459","-2.8901","1.1100","-0.1214","-2.2619","0.5250","0.2480","0.7717","0.9094","-0.6893","-0.3276","-0.1391","-0.0554","-0.0598","378.6600"],["1","-0.9663","-0.1852","1.7930","-0.8633","-0.0103","1.2472","0.2376","0.3774","-1.3870","-0.0550","-0.2265","0.1782","0.5078","-0.2879","-0.6314","-1.0596","-0.6841","1.9658","-1.2326","-0.2080","-0.1083","0.0053","-0.1903","-1.1756","0.6474","-0.2219","0.0627","0.0615","123.5000"],["2","-1.1582","0.8777","1.5487","0.4030","-0.4072","0.0959","0.5929","-0.2705","0.8177","0.7531","-0.8228","0.5382","1.3459","-1.1197","0.1751","-0.4514","-0.2370","-0.0382","0.8035","0.4085","-0.0094","0.7983","-0.1375","0.1413","-0.2060","0.5023","0.2194","0.2152","69.9900"],["2","-0.4260","0.9605","1.1411","-0.1683","0.4210","-0.0297","0.4762","0.2603","-0.5687","-0.3714","1.3413","0.3599","-0.3581","-0.1371","0.5176","0.4017","-0.0581","0.0687","-0.0332","0.0850","-0.2083","-0.5598","-0.0264","-0.3714","-0.2328","0.1059","0.2538","0.0811","3.6700"],["4","1.2297","0.1410","0.0454","1.2026","0.1919","0.2727","-0.0052","0.0812","0.4650","-0.0993","-1.4169","-0.1538","-0.7511","0.1674","0.0501","-0.4436","0.0028","-0.6120","-0.0456","-0.2196","-0.1677","-0.2707","-0.1541","-0.7801","0.7501","-0.2572","0.0345","0.0052","4.9900"],["7","-0.6443","1.4180","1.0744","-0.4922","0.9489","0.4281","1.1206","-3.8079","0.6154","1.2494","-0.6195","0.2915","1.7580","-1.3239","0.6861","-0.0761","-1.2221","-0.3582","0.3245","-0.1567","1.9435","-1.0155","0.0575","-0.6497","-0.4153","-0.0516","-1.2069","-1.0853","40.8000"],["7","-0.8943","0.2862","-0.1132","-0.2715","2.6696","3.7218","0.3701","0.8511","-0.3920","-0.4104","-0.7051","-0.1105","-0.2863","0.0744","-0.3288","-0.2101","-0.4998","0.1188","0.5703","0.0527","-0.0734","-0.2681","-0.2042","1.0116","0.3732","-0.3842","0.0117","0.1424","93.2000"],["9","-0.3383","1.1196","1.0444","-0.2222","0.4994","-0.2468","0.6516","0.0695","-0.7367","-0.3668","1.0176","0.8364","1.0068","-0.4435","0.1502","0.7395","-0.5410","0.4767","0.4518","0.2037","-0.2469","-0.6338","-0.1208","-0.3850","-0.0697","0.0942","0.2462","0.0831","3.6800"],["10","1.4490","-1.1763","0.9139","-1.3757","-1.9714","-0.6292","-1.4232","0.0485","-1.7204","1.6267","1.1996","-0.6714","-0.5139","-0.0950","0.2309","0.0320","0.2534","0.8543","-0.2214","-0.3872","-0.0093","0.3139","0.0277","0.5005","0.2514","-0.1295","0.0428","0.0163","7.8000"],["10","0.3850","0.6161","-0.8743","-0.0940","2.9246","3.3170","0.4705","0.5382","-0.5589","0.3098","-0.2591","-0.3261","-0.0900","0.3628","0.9289","-0.1295","-0.8100","0.3600","0.7077","0.1260","0.0499","0.2384","0.0091","0.9967","-0.7673","-0.4922","0.0425","-0.0543","9.9900"],["10","1.2500","-1.2216","0.3839","-1.2349","-1.4854","-0.7532","-0.6894","-0.2275","-2.0940","1.3237","0.2277","-0.2427","1.2054","-0.3176","0.7257","-0.8156","0.8739","-0.8478","-0.6832","-0.1028","-0.2318","-0.4833","0.0847","0.3928","0.1611","-0.3550","0.0264","0.0424","121.5000"],["11","1.0694","0.2877","0.8286","2.7125","-0.1784","0.3375","-0.0967","0.1160","-0.2211","0.4602","-0.7737","0.3234","-0.0111","-0.1785","-0.6556","-0.1999","0.1240","-0.9805","-0.9829","-0.1532","-0.0369","0.0744","-0.0714","0.1047","0.5483","0.1041","0.0215","0.0213","27.5000"]]}}
%---
%[output:6537df8b]
%   data: {"dataType":"text","outputData":{"text":"First few rows: \n","truncated":false}}
%---
%[output:34c8ea4e]
%   data: {"dataType":"text","outputData":{"text":"    <strong>Time<\/strong>       <strong>V1<\/strong>          <strong>V2<\/strong>           <strong>V3<\/strong>          <strong>V4<\/strong>          <strong>V5<\/strong>           <strong>V6<\/strong>           <strong>V7<\/strong>           <strong>V8<\/strong>          <strong>V9<\/strong>          <strong>V10<\/strong>         <strong>V11<\/strong>         <strong>V12<\/strong>         <strong>V13<\/strong>         <strong>V14<\/strong>         <strong>V15<\/strong>          <strong>V16<\/strong>          <strong>V17<\/strong>          <strong>V18<\/strong>          <strong>V19<\/strong>          <strong>V20<\/strong>          <strong>V21<\/strong>           <strong>V22<\/strong>          <strong>V23<\/strong>         <strong>V24<\/strong>         <strong>V25<\/strong>          <strong>V26<\/strong>          <strong>V27<\/strong>           <strong>V28<\/strong>       <strong>Amount<\/strong>    <strong>Class<\/strong>\n    <strong>____<\/strong>    <strong>________<\/strong>    <strong>_________<\/strong>    <strong>________<\/strong>    <strong>________<\/strong>    <strong>_________<\/strong>    <strong>_________<\/strong>    <strong>_________<\/strong>    <strong>________<\/strong>    <strong>________<\/strong>    <strong>_________<\/strong>    <strong>________<\/strong>    <strong>________<\/strong>    <strong>________<\/strong>    <strong>________<\/strong>    <strong>________<\/strong>    <strong>_________<\/strong>    <strong>_________<\/strong>    <strong>_________<\/strong>    <strong>_________<\/strong>    <strong>_________<\/strong>    <strong>__________<\/strong>    <strong>_________<\/strong>    <strong>_________<\/strong>    <strong>________<\/strong>    <strong>________<\/strong>    <strong>_________<\/strong>    <strong>__________<\/strong>    <strong>_________<\/strong>    <strong>______<\/strong>    <strong>_____<\/strong>\n\n     0       -1.3598    -0.072781      2.5363      1.3782     -0.33832      0.46239       0.2396    0.098698     0.36379     0.090794     -0.5516     -0.6178    -0.99139    -0.31117      1.4682      -0.4704      0.20797     0.025791      0.40399      0.25141     -0.018307      0.27784     -0.11047    0.066928     0.12854     -0.18911       0.13356    -0.021053    149.62      0  \n     0        1.1919      0.26615     0.16648     0.44815     0.060018    -0.082361    -0.078803    0.085102    -0.25543     -0.16697      1.6127      1.0652      0.4891    -0.14377     0.63556      0.46392      -0.1148     -0.18336     -0.14578    -0.069083      -0.22578     -0.63867      0.10129    -0.33985     0.16717      0.12589    -0.0089831     0.014724      2.69      0  \n     1       -1.3584      -1.3402      1.7732     0.37978      -0.5032       1.8005      0.79146     0.24768     -1.5147      0.20764      0.6245    0.066084     0.71729    -0.16595      2.3459      -2.8901         1.11     -0.12136      -2.2619      0.52498         0.248      0.77168      0.90941    -0.68928    -0.32764      -0.1391     -0.055353    -0.059752    378.66      0  \n     1      -0.96627     -0.18523       1.793    -0.86329    -0.010309       1.2472      0.23761     0.37744      -1.387    -0.054952    -0.22649     0.17823     0.50776    -0.28792    -0.63142      -1.0596     -0.68409       1.9658      -1.2326     -0.20804       -0.1083    0.0052736     -0.19032     -1.1756     0.64738     -0.22193      0.062723     0.061458     123.5      0  \n     2       -1.1582      0.87774      1.5487     0.40303     -0.40719     0.095921      0.59294    -0.27053     0.81774      0.75307    -0.82284      0.5382      1.3459     -1.1197     0.17512     -0.45145     -0.23703    -0.038195      0.80349      0.40854    -0.0094307      0.79828     -0.13746     0.14127    -0.20601      0.50229       0.21942      0.21515     69.99      0  \n     2      -0.42597      0.96052      1.1411    -0.16825      0.42099    -0.029728       0.4762     0.26031    -0.56867     -0.37141      1.3413     0.35989    -0.35809    -0.13713     0.51762      0.40173    -0.058133     0.068653    -0.033194     0.084968      -0.20825     -0.55982    -0.026398    -0.37143    -0.23279      0.10591       0.25384      0.08108      3.67      0  \n     4        1.2297        0.141    0.045371      1.2026      0.19188      0.27271    -0.005159    0.081213     0.46496    -0.099254     -1.4169    -0.15383    -0.75106     0.16737    0.050144     -0.44359    0.0028205     -0.61199    -0.045575     -0.21963      -0.16772     -0.27071      -0.1541    -0.78006     0.75014     -0.25724      0.034507    0.0051678      4.99      0  \n     7      -0.64427        1.418      1.0744     -0.4922      0.94893      0.42812       1.1206     -3.8079     0.61537       1.2494    -0.61947     0.29147       1.758     -1.3239     0.68613    -0.076127      -1.2221     -0.35822       0.3245     -0.15674        1.9435      -1.0155     0.057504    -0.64971    -0.41527    -0.051634       -1.2069      -1.0853      40.8      0  \n\n","truncated":false}}
%---
%[output:2ef32d5f]
%   data: {"dataType":"text","outputData":{"text":"Number of Rows and Columns: \n","truncated":false}}
%---
%[output:697c5e08]
%   data: {"dataType":"text","outputData":{"text":"      284807          31\n\n","truncated":false}}
%---
%[output:8d19c955]
%   data: {"dataType":"text","outputData":{"text":"Column Names: \n","truncated":false}}
%---
%[output:167f1eff]
%   data: {"dataType":"text","outputData":{"text":"    {'Time'}    {'V1'}    {'V2'}    {'V3'}    {'V4'}    {'V5'}    {'V6'}    {'V7'}    {'V8'}    {'V9'}    {'V10'}    {'V11'}    {'V12'}    {'V13'}    {'V14'}    {'V15'}    {'V16'}    {'V17'}    {'V18'}    {'V19'}    {'V20'}    {'V21'}    {'V22'}    {'V23'}    {'V24'}    {'V25'}    {'V26'}    {'V27'}    {'V28'}    {'Amount'}    {'Class'}\n\n","truncated":false}}
%---
%[output:0cbb2fa5]
%   data: {"dataType":"text","outputData":{"text":"Datatypes of each columns: \n","truncated":false}}
%---
%[output:1b391773]
%   data: {"dataType":"text","outputData":{"text":"      Time: [1×1 struct]\n        V1: [1×1 struct]\n        V2: [1×1 struct]\n        V3: [1×1 struct]\n        V4: [1×1 struct]\n        V5: [1×1 struct]\n        V6: [1×1 struct]\n        V7: [1×1 struct]\n        V8: [1×1 struct]\n        V9: [1×1 struct]\n       V10: [1×1 struct]\n       V11: [1×1 struct]\n       V12: [1×1 struct]\n       V13: [1×1 struct]\n       V14: [1×1 struct]\n       V15: [1×1 struct]\n       V16: [1×1 struct]\n       V17: [1×1 struct]\n       V18: [1×1 struct]\n       V19: [1×1 struct]\n       V20: [1×1 struct]\n       V21: [1×1 struct]\n       V22: [1×1 struct]\n       V23: [1×1 struct]\n       V24: [1×1 struct]\n       V25: [1×1 struct]\n       V26: [1×1 struct]\n       V27: [1×1 struct]\n       V28: [1×1 struct]\n    Amount: [1×1 struct]\n     Class: [1×1 struct]\n\n","truncated":false}}
%---
%[output:3f164526]
%   data: {"dataType":"text","outputData":{"text":"Missing values in each column:\n","truncated":false}}
%---
%[output:7279db01]
%   data: {"dataType":"text","outputData":{"text":"     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0     0\n\n","truncated":false}}
%---
%[output:903eb701]
%   data: {"dataType":"text","outputData":{"text":"Checking and Removing Duplicate Rows...\n","truncated":false}}
%---
%[output:445f3dc1]
%   data: {"dataType":"text","outputData":{"text":"Number of duplicate rows removed:\n","truncated":false}}
%---
%[output:707b9e8e]
%   data: {"dataType":"text","outputData":{"text":"        1081\n\n","truncated":false}}
%---
%[output:94e7c12d]
%   data: {"dataType":"text","outputData":{"text":"Class Distribution: \n","truncated":false}}
%---
%[output:37d2ca71]
%   data: {"dataType":"text","outputData":{"text":"  Value    Count   Percent\n      0    283253     99.83%\n      1      473      0.17%\n","truncated":false}}
%---
%[output:3cd06da0]
%   data: {"dataType":"text","outputData":{"text":"Mean of Amount:\n","truncated":false}}
%---
%[output:890a8c6a]
%   data: {"dataType":"text","outputData":{"text":"   88.4727\n\n","truncated":false}}
%---
%[output:6bc5656e]
%   data: {"dataType":"text","outputData":{"text":"Standard Deviation of Amount:\n","truncated":false}}
%---
%[output:0a94b1d3]
%   data: {"dataType":"text","outputData":{"text":"  250.3994\n\n","truncated":false}}
%---
%[output:61607fd9]
%   data: {"dataType":"text","outputData":{"text":"After scaling:\n","truncated":false}}
%---
%[output:960385d1]
%   data: {"dataType":"text","outputData":{"text":"New Mean:\n","truncated":false}}
%---
%[output:6e6c2891]
%   data: {"dataType":"text","outputData":{"text":"   4.1672e-17\n\n","truncated":false}}
%---
%[output:2ba5764a]
%   data: {"dataType":"text","outputData":{"text":"New Standard Deviation:\n","truncated":false}}
%---
%[output:5b631501]
%   data: {"dataType":"text","outputData":{"text":"    1.0000\n\n","truncated":false}}
%---
%[output:29521ed8]
%   data: {"dataType":"text","outputData":{"text":"Accuracy:\n","truncated":false}}
%---
%[output:7d50576b]
%   data: {"dataType":"text","outputData":{"text":"    0.9418\n\n","truncated":false}}
%---
%[output:13c30698]
%   data: {"dataType":"text","outputData":{"text":"Confusion Matrix:\n","truncated":false}}
%---
%[output:4d57a8a6]
%   data: {"dataType":"image","outputData":{"dataUri":"data:image\/png;base64,iVBORw0KGgoAAAANSUhEUgAAAYMAAAEhCAYAAACdsMz3AAAQAElEQVR4AeydB3xUxdrGnyQkIYQSAqGGQGgiikpTQZQogiDNgiKooBS7KKBXVC4oih0rKop4ARVUECkXRVFEPkC4IEUQEKSHXgMkkELy7TOyYRMS2CzZzdmzD7\/M7ilzZub9zzLPOfPOzAmOjo7OUhAD\/Qb0G9BvILB\/A8HQPxEQAREQgYAnIDEI+J+AANiegAwUATcISAzcgKQoIiACImB3AhIDu9ew7BMBERABNwhIDNyAZN0oKpkIiIAIFA4BiUHhcFQqIiACIuDXBCQGfl19KrwIiIDdCfjKPomBr0grHxEQARGwMAGJgYUrR0UTAREQAV8RkBj4irTyEYHcBLQvAhYiIDGwUGWoKCIgAiJQVAQkBkVFXvmKgAiIgIUISAy8UhlKVAREQAT8i4DEwL\/qS6UVAREQAa8QkBh4BasSFQERsDsBu9knMbBbjcoeERABEfCAgMTAA2i6RAREQATsRkBiYLcalT3nT0ApiEAAEpAYBGCly2QREAERyE3ANmLQqFEj9O7dW0EM9BvQb8Dyv4HcDbEV9m0jBg0bNsQVN\/dF5NX3nSXonPi4\/xuIv6Evbu3UHvGRmQpiUGi\/gT59+lih7T+jDLYRA1q2en8QJqwPVhCDQvkN\/Lw9GIf27sTPX45WEINC+w2wrbJisJUYWBGwyiQCIuBbAsrNMwISA8+46SoREAERsBUBiYGtqlPGiIAIiIBnBCQGnnHTVUVBQHmKgAh4jYDEwGtolbAIiIAI+A8BiYH\/1JVKKgIiIAJeI2ARMfCafUpYBERABETADQISAzcgKYoIiIAI2J2AxMDuNSz7RMAiBFQMaxOQGFi7flQ6ERABEfAJAYmBTzArExEQARGwNgGJgbXrxz9Kp1KKgAj4PQGJgd9XoQwQAREQgfMnIDE4f4ZKQQREQAT8nsA5xMDv7ZMBIiACIiACbhCQGLgBSVFEQAREwO4EJAZ2r2HZJwLnIKDTIkACEgNSUBABERCBACcgMQjwH4DMFwEREAESkBiQgl2D7BIBERABNwlIDNwEpWgiIAIiYGcCEgM7165sEwERsDuBQrNPYlBoKJWQCIiACPgvAYmB\/9adSi4CIiAChUZAYlBoKJWQCBQuAaUmAr4kIDHwJW3lJQIiIAIWJSAxsGjFqFgiIAIi4EsCEgNf0nbmpW8REAERsBgBiYHFKkTFEQEREIGiICAxKArqylMERMDuBPzOPomB31WZCiwCIiAChU9AYlD4TJWiCIiACPgdAYmB31WZClzUBJS\/CNiRgMTAjrUqm0RABESggAQkBgUEpugiIAIiYEcCEgPXWtW2CIiACAQoAYlBgFa8zBYBERABVwISA1ca2hYBEbA7AdmXDwGJQT5gdFgEREAEAomAxCCQalu2ioAIiEA+BCQG+YDRYf8joBKLgAh4TkBi4Dk7XSkCIiACtiEgMbBNVcoQERABEfCcgH+Igef26UoREAEREAE3CFhODIoVK4aBAwdi1qxZ+O233\/Drr7\/iww8\/RN26dd0wR1FIoO\/lUZjTNw5rBtTEXwNrYkW\/ePynS2VcVjmcp3OEy6tF4KvuVfHHY\/Em7pr+8ZjRMxZdGpTKEU87IpCbwE29H8eE5bsxeW1SnmHof6bnvkT7FiZgOTF47LHH0LlzZ6SmpmLatGlYu3Yt6tevj5deekmC4MYPaUir8uh\/VVlUKV0M+5MzsGF\/GjKzstC8egTe6VgR18SXyE6F26+3izEikZkF\/H0gDbuOnkSd8mH493Xl8dhVZbPjakMEchOoGBeP0PDiSE9LxfHkY2eE1OMpuS85277OFTEBS4lBkyZN0KpVK+zfvx9PPvkkXnnlFTzwwAOYMWMGKlSogDvvvLOIcVk7+yvjInB9bUdjHxSEaWuO4pqPtqHDuET0mrwLbOgrliqGzvVLZhtx\/+VRqOQ4tvtoBvrN2IP2YxPR6pNtGLPkMIIcsbpeUhqt60Q6tvQnAmcSqFA1zhycO3Ui7m5S9YzwykN3mPP68A8ClhKD5s2bIyoqCv\/73\/+wfv36bIIzZ87E4cOHUa9ePVSqVCn7uDZyEqhYMgQlw4JxMOUkpq85ln1yxa5UrNiZahr4uo67fp5oWzfSPAGkZmRhwsojmLf59F3c6\/MOYs3eVESXCMG1NR3iwgsURCAXgXKVqiAjPQ0H9+zMdUa7\/kjAUmIQFxeH9PR0bNq0KQfLDRs2GDGIjo5G9erVc5zTzmkC7OphCA8JMg356TNAiTDe6wPJaZnmcGyZUIQXC8LhEyex0iEW5qDLx8YD6UY8akaHuhz1bFNX2Y\/Apc2vRWTpKLArKHHTX\/YzMAAtspQYxMTEGDHYsWNHjqrIyMhAlqPfOywsDLGxsTnOaec0gTkbU7BqdypKFQ\/GQ1eWBbt4Ih1PCgOvjkZLh6+ATwELth43F1AIgv\/RB7Of30epcEv9RPIrpo77mEC5yrGIiCxlngxu7jsAE1fsMU5kfr\/05U+4rEUrH5dI2Z0vAcv9T2ejz8Y\/t2G7d+82h0JCQsy3Ps4kwLv+p3\/Yh9kbklG9bChGdqqIZY\/WwH0O38AJR3fQ+4sO4b2Fh8yF2w6ng+JAsaji8BuYgy4fNRzXu+xqUwRyEIitdYHDeRyOqPIVUc2xvW9XIhI3rjODFepe2hSPvzEGbe7oleMa7VibwPmJgbVtC7jSsWF\/pFlZ8xRA47cnpYOjiY6mZqKco\/+\/+6Wl0enCfxzIfIrY6hAE+hjubVIGrsNO+7eIRoNKZw5DZZoKIkACJUtHIfPkSWxb\/yeG9uyAfu0a4\/EOV+D5ezqaYyXLlEXbbn1QpUZtRlfwAwJ+IwZOx\/FJxw\/QD7gWSRH7NC2Dm+qXROrJLLwy9wCu\/2S7GU3EEUWLth0HRxNRLGqXCzO+g8mrjiLpRCboVB57WxXMvCcWP\/Wphr6OdHYfywCfJorEEGVqeQIfDH4E3S6tgAGdm2P9yiXZ5eX2D19+ihMpyagQWwP1GjfLPqcNaxOwlBjs27cP9AtUz+Uk5kS0oKAgpKWlITEx0dpEi7B0zeIiEOpwHs\/fkoLxy5KyS8Kho2\/NP4hdRzKMICScGiE0ceURDJi5B6v3pCLM0ftGkYgqHoKZfyXje0dwJOV47M9ORhuBSaDAVu\/cvB4pR5NQLDQUzuGnBU5EF\/icgKXEYNu2bQh1\/IBq1qyZA0SdOnUQFRWFgwcPYuvWrTnOaec0AaezNyUt6\/TBU1scXpqSngk28JGnRhbx1Pwtx3Hr5ztQ\/63NuGDEJjQZuQVPfrcXHKZKYUlMymA0BRE4g0DDa1ojtla9M447D9D\/dzJDvx8nD6t\/W0oMFi5caIaQcvKZ6\/IT7du3N2Kwbt06OB3JVgdbFOWjb4D5lo903OZzwyVcVjkcJUKDkeU4lpEJNKpaHD\/2qgYuVXFXw9KOo6f\/6Dy+rHJx0MG8YteJ0ye0JQIOAlUcfoCRPyzHM6MmodO9jziO5Pyrc0kTlIqK1rDTnFgsvxdspRIuXboUixYtQuXKlTFixAgMGTIEo0aNQseOHbF371588cUXViqu5cqyNPEEMjKzTEPfo1GZ7PJFhgWjV9Mo0Gew99hJLHB0Iy3bcQL7kk8iIjQIrWtHgnF4Ab8HXB2NuLKh2OnoVvphfTIPK4hANoGdW\/7G36uWmf1Lr2qFpq3am21+cPuGbn1RLCwcG1cvx2+zpvKwgh8QsJQYkBfXIJoyZYrpLmrXrh0uvPBC\/P3333juuedyzEpmXIWcBD5cfBiLtp0Au4sGJZTDr\/fF4b89YzG3bxza1InECUc30bd\/HsWKU5PMpji2jzgcyFc4fA0\/OxzH03vEgt+Meyw1E+Mcfocth9JzZqI9EXAQmPzh69i2fg04C3ngW2Px7ve\/m8BtHtuxaT2mfDzCEVN\/\/kLgvMSAXTl33XUXypT55y6U+6NHj8bs2bMxdepU9OjRo8AcOMeATwVt27ZFs2bN0LJlS\/Tu3RurV68ucFqBdgHnGXCNoXG\/J5klKWJKFjNLTnCC2erdqXjmh30Y+ds\/8wzI5pvVR\/HCnP1m+Gnp8GBcEBNmupI4I3mAw7FMBzPjKYhAbgKcU\/DWwF7mzp+zkCtXrwUGbvNp4I3HeuDP\/83PfZn2fU7A\/Qw9FoMOHTrg\/fffR5cuXVC+fHlwxE\/\/\/v1x8cUXo2TJkqhYsSJ69eqFbt26uV8axTxvAhSEl+ceQItRW1H\/zU3GKXzJO5vR5YsdmJVHl8\/0tcfQcVwinA5kxu06YQfmOxzL510YJWBrAhSEEf17oucV1XFb\/SgTuM1jPGdr421onEdiwIaf\/fjh4Y5+wY0bkZKSgqZNm6JWrVpISkoyXToUCvJq06aNEQpuK4iACIiACFiTgEdiwKGedPLu2bMHb7zxBnbt2mXEgE8E3P7555\/x5ZdfgkNF+YTQoEEDa1qvUomA\/xJQyUWgUAl4JAalS5dGRESEeSJg488S1a5dG0FBQfjrr7\/Afn8GjjPmvAFOJGMcBREQAREQAWsS8EgMuCQEg9Ok+Ph4VK1a1cwQdi4\/XcbhVKYQcElqzhx2xtW3CIiACIiA9Qh4JAZcEoK+AXYBJSQkmBE\/5cqVA99QtmTJEmMlHccUCB5zCoQ5oY9zElAEERABEfA1AY\/EgLOAFyxYgBIlSuDll1\/G\/fffb9YU4vDPyMhITJ48OXtY6Zw5c4xT2deGKT8REAEREAH3CXgkBkz+gw8+ME5irhd06NAhzJo1C6+++iqSk5ON7+Dw4cMYN24cxo4dy+gKIiACIiAC2QSst+GxGNBBTEHgukE33ngjhg0bZhzKmzdvxsMPPwwe+\/TTT61nsUokAiIgAiJwBgGPxeCMlBwHOP+AM4fvvPNO3HPPPeBKo47D+hMBERABEbA4AY\/FoEaNGuAicvQPcDQR7XzsscfwzDPPmFnJ9CN88skn4BIVPKcgAgFCQGaKgF8S8FgM7r33XlxyySVmvgGfANjocx0hUuDqo1xuukqVKnjwwQd5SEEEREAERMDCBDwSg7i4OFx00UXm3QNDhw7F8uXLzQxkTkbjJLThw4ebJ4QdO3aAcZ1PDhbmoKKJgAiIQEAT8EgMuBQFJ5XxNZV8CiBBLlDHtYq2bNliXkBDUeCaRRSIChUqMIrfBxkgAiIgAnYl4JEY5IZBYahevTo4K5nvHsh9XvsiIAIiIALWJuCRGHBWMecTcNIZnxIaN24M3v0fOXLEdBnR5CZNmiAmJsZMOONTAo8piIAIiIC1CQRu6TwSg40bN4LzCbjcxLvvvguOIuLM4+3bt5uVSgcMGGDmHURFReHPP\/80xwIXsSwXAREQAesT8EgMaNaHH35oBCE2NtY8FdB\/MH78eJQqVQrXXHONmWOwdu1aM\/yU8RVEQAREQASsS8BjMVi\/fj169uyJBx54wMw4vuOOO8D1itiFNH\/+fPNkwLkG6iKybuUHWMlkrgiIwFkIeCwGTJNLUqxcuRLLli0zS1HwGFcz5Qtvl72vuAAAEABJREFUuFYRz\/OYggiIgAiIgLUJnJcYVKpUCb1798bAgQPzDFy4buLEiaAz2doYVDoREAERCGwCHovBzTffjM8++wx9+vQxy0\/wxfi5A30HfFl+SEgIvPlPaYuACIiACJwfAY\/EgAvSderUCRxBxFnGP\/74I44dOwb6B6ZNmwbONeAbzniOTw2LFy8+v1LqahEQAREQAa8S8EgM6tSpA+ebzbgw3QsvvGCEgCJBMbj77rvBb84zuPLKK71qgBIXAREIBAKy0dsEPBIDLjEREREBvtSGo4roKOZTAY9xEhoLPWHCBOzduxcJCQngDGUeUxABERABEbAmAY\/EIC9TEhMTzasvK1asaE5THLg2UXR0NPgkAf0TAREQARGwLAGPxIANPYeQli1bNvt9BZxfQCu5RhG\/nYHOYwbnvr5FIBcB7YqACFiAQLAnZdi2bRs4u5gjhZ5\/\/nm0adPGLDmRmppqhpHy3QY33HAD+JRw\/PhxcM0iT\/LRNSIgAiIgAr4h4JEYsGgcVsrRQnzj2eOPPw42+nyhDdcrGjduHJ577jnjK+A6RhQOXqMgAiIgAiJgTQIeiwEdx1yO4vPPP8eqVavAbqI333wTK1asAIeVMnD7nXfesablKpUIiIAIiEA2AY\/FgCnQQfz+++\/jqaeeMt1EfLENX3PJyWYM3OYxxlUQAREQARGwLoHzEgPrmqWSiYAI+IaAcrELAbfE4IorrsDs2bPx22+\/FTjwOl5vF2CyQwREQATsSMAtMWD\/P99sxiUnChp4Ha+3IzzZJAIiIAJ2IeCWGHCJ6ptuugmtW7cucOB1vN4uwALIDpkqAiIQQATcEoOC8GjYsKF5y1lBrlFcERABERCBoiVQYDFo27YtJk2aBM4l4MJ0rsXnGkRPPvkkpk6diieeeAK5z7vG1bYIiIAIiEARE3DJvkBiMGDAADz99NOIjY0Fl6LIveYQZxyHhoaaNYpuueUWDB8+XILgAlubIiACImBVAm6LAd9f0L59e2PHvHnz0K9fP7MkhTlw6oMT0bp164axY8eaGckcRdS1a9dTZ\/UlAiIgAiJgVQJui8GNN94I3vVPnz7dTDLLbzIZl7P++OOP8dVXXyE4OBicfKbuIqtWv8plXwKyTAQKRsAtMahVqxYqVaqEPXv2gO8pcCcLzi\/Yt28f+H6D3N1J7lyvOCIgAiIgAr4j4JYYcHVSvuKSy09w+Wp3ird582bzKky+8IYvw3HnGsURAREQAREoGgJuiUHRFE255kNAh0VABESg0Am4JQZ8GuDLbEqUKGG6fdwpBbuHGJ8zkLmiqTvXKI4IiIAIiEDREHBLDPgym+3btyMmJgZ8aY07RWU8xqefYevWre5cojgiIAIiIAIkUATBLTFguX755RecPHkSt99+u3mzGY\/lF\/jmM8bjeS5uxxFG3FYQAREQARGwJgG3xeC7777D0qVLzVITzz77LMaMGYO77roLjRo1MiONmjRpYvY5M3nw4MEm3uLFi8GX31jTdJVKBERABETAScBtMeDdPUXgp59+MtfWr18fDz\/8MPhym2+\/\/Rbvvfee2ef7j7OysjBnzhzw\/ci8zlzgg49uF2RiRscMBTEolN\/AS81PoubFjfHStCWFGJRWoPP0QVPoURZuiwFTZ8M+ZMgQPProo\/j1119x8OBBpKWl8ZT55ryC77\/\/Hn379gWfDjgU1Zz00cecLz\/G4JuaKohBofwGxgx+AKsOBKHjjGIKYlBovwEfNYcFzqZAYuBM\/Y8\/\/sCgQYPA5SlatmyJZs2agd9csmLYsGHgshTOuPoWAREQARGwPgGPxMD6ZhVJCZWpCIiACPgtAYmB31adCi4CIiAChUdAYlB4LJWSCIiA3QnY2D6JgY0rV6aJgAiIgLsEJAbuklI8ERABEbAxAYmBjStXphWEgOKKQGATOG8xiIqKQp8+fTBy5Egz8axp06ZmHsIll1wS2GRlvQiIgAj4EYHzEgOKwDfffIPevXujcePGqFevHvjug1atWhlh4PuS9ZYzP\/o1qKgiIAIBS8BjMeC7jrk2UUhICBYuXAguc02Kqamp4Aqn3G7Xrh169erFzaIMylsEREAEROAcBDwSgzJlyoANPdP+6KOPMHDgQBw9epS74PsLuFzFqFGjkJmZiYSEBDC+OakPERABERABSxLwSAxq1qxpuoP4noNJkyblaRiP83x0dDT0DmTonwiIgDcJKO3zJuCRGISFhSE0NBRcnZSL1+VVCh7neXYjMeQVR8dEQAREQASsQcAjMThy5AiOHz8OvtaSr7fMyxQe53nGY\/y84uiYCIiACIiANQh4JAZr165FYmKieR8yl6vOPWKIIjBgwABUrVrVxGN8a5irUvgfAZVYBETAFwQ8EgMW7Ouvvwbv+Nu2bQu+3IZPAuw6uu+++zBlyhS0aNEChw8fBuMxvoIIiIAIiIB1CXgsBnPnzsVrr72G3bt3o1y5cihVqhTCw8PBN6Bx9NDevXvx7rvvgvGsa75KJgIiIAIiQAIeiwEvZkN\/yy23oF+\/fpgwYQImT55svh9\/\/HHceuutmDVrFqPlF3RcBERABETAIgTOSwycNixdutTMOB4xYoT5Xrx4MTiayHle3yIgAiIgAtYm4JEY0D\/w0EMPmclmnHB2tsB4jG9tDCqdCIiAVwgoUb8h4JEYxMXF4eabb0aXLl3OGRiP8f2GiAoqAiIgAgFIwCMx4MxijiCijyB3mDdvHrZs2YK0tDQsWbIEXKxu1apVAYhWJouACIiA\/xDwSAy4KN0HH3wA+ghyh6eeegpcxG7MmDG46KKL0LJlS6SkpPgPEZXUTQKKJgIiYCcCHomBOwCmTZuGPXv2oHnz5oiPj3fnEsURAREQAREoIgJeE4OkpCSkp6ejdOnSqFChQhGZp2xFQAREQATcIZCXGLhz3Tnj8E1nfAsaBYH+g3NeoAgiIAIiIAJFRsAjMeBQUQ4ZzW9I6ZAhQzB8+HDzRMAX3ciBXGT1q4xFQAREwC0CHokBh4pyyGh+Q0v54hu+\/vLQoUOYOHGiJqC5VRWKJAI+JKCsRCAXAY\/E4GxDS51DTd966y10795daxPlAq5dERABEbAiAY\/EgENLN23ahBkzZuQ5vJTDTbla6eHDh61os8okAiIgAiKQi4BHYlC3bl3QZ\/DSSy+BXUa50tRukRJQ5iIgAiJQcAIeiUHZsmURERGB5ORksMuo4NnqChEQAREQASsR8EgM1q1bB3YVURQaNmxoJXtUFhEQARGwPQFvGOiRGHDuwFdffWVGCb3xxhvg0hODBg3KcxVTdidxKKo3Cq80RUAEREAECoeAR2LQoEED8AU2bORLlChh3m7WuXPnPFcw5RBU+RUKp7KUigiIgAh4i4BHYkA\/QX6rljqHljq\/GY\/xvWWA0hUBWxGQMSJQRATcEoNGjRph6tSpGD9+vBk9RH9BfquWclipa2A8xi8i+5StCIiACIiAGwTcEoPQ0FBERkaaEBISAv0TAREQARGwFwG3xMBeJheVNcpXBERABKxLQGJg3bpRyURABETAZwQkBj5DrYxEQATsTsCf7SuQGMTExGD06NGYPXu224GOZzqg\/RmSyi4CIiACdidQIDFwOpJLliwJdwMdz7zO7iBlnwiIgAj4M4ECicHevXsxdOhQM+GMk87cCU899RT0cht\/\/omo7IaAPkTA5gQKJAYZGRnYsGEDFi9e7HZYtmwZUlJSbI5R5omACIiAfxMokBj42lQulc2ZzK+++qqvs7Zlftfd2gNvTF2IiasO4Os1Sfhi+R4Mn\/gTLm3Rypb2yqjCI9D38ijM6RuHNQNq4q+BNbGiXzz+06UyLqscfkYml1eLwFfdq+KPx+JN3DX94zGjZyy6NCh1RlwdsA4By4pB06ZNwfclVK1a1cu0AiP52x4ehJ6DXka1OvWRciQJ2zesQXpaGupc2hQPvDASDa9uHRggZGWBCQxpVR79ryqLKqWLYX+yo3dgfxoys7LQvHoE3ulYEdfEl8hOk9uvt4sxIpGZBfx9IA27jp5EnfJh+Pd15fHYVWWz42rDWgQsJwZc\/G7IkCF4\/fXXISEonB8LG\/yWnbsjvHgE5s+chEfaXIKBnZthcPfW2PrXnyhXsQpa39GrcDJTKrYicGVcBK6v7Wjsg4Iwbc1RXPPRNnQYl4hek3eZhr5iqWLoXL9kts33Xx6FSo5ju49moN+MPWg\/NhGtPtmGMUsOI8gRq+slpdG6TqRjS39WI+CWGNABTEfwsGHDsH37dq\/aQKd0u3btEBQUhD\/\/\/BNpjrtXr2YYAIlf07ErYqpUw9b1f+KT5\/vjePIxY3XixnVYOmcmMtLTULFavBEFc0IfInCKQMWSISgZFoyDKScxfc0\/vxueWrErFSt2poINfF3HXT+Pta0baZ4AUjOyMGHlEczbfNpX+Pq8g1izNxXRJUJwbc0SjO7ToMzOTcAtMaADmI7glStXmncYnDtZz2PQSb169Wr861\/\/wo8\/\/uh5Qroym0BsrXqOx\/pMrF70a7YQOE9+9d5wdL80BgM7XYkDe3Y6D+tbBAwBdvUwhIcEmYbcHDz1USKMUgAkp2WaI7FlQhFeLAiHT5zESodYmIMuHxsPpBvxqBkd6nJUm1Yh4JYY+LKwzz77LPr27WtGK\/kyX7vmFRFZElExFZGemop9O7dh0IdfY\/zSnXIg27XCC9muORtTsGp3KkoVD8ZDV5YFu3giHU8KA6+ORkuHr4BPAQu2Hje5UgiCg8zmWT9KhVuu2TlreQPlpGrF5jVd6+JGoCAEBQej4739cFmL65F8NAnsIqITkP4Ev3Yg27z+ito83vU\/\/cM+zN6QjOplQzGyU0Use7QG7rs8Cicc3UHvLzqE9xYeMsXcdjgdFAeKRRWH38AcdPmo4bjeZVebFiMgMbBYhXirOHQeR5WLwbQxb+PBay\/EgI5XYNi9HbHN4UegA\/mm+wZ4K2ul68cE2LA\/0qyseQqgGduT0rFhfxqOpmainKP\/v\/ulpdHpwn8cyHyK2OoQBPoY7m1SBq7DTvu3iEaDSuFMQsGiBCQGFq0YbxRrlcNnMPHtYdlJb1i5BD9NGovU4ymoEl8Hja9tl31OGyJAAn2alsFN9Usi9WQWXpl7ANd\/st2MJuKIokXbjqOi4wmAYlG7XJjxHUxedRRJJzJBp\/LY26pg5j2x+KlPNfR1pLP7WIZ5mmC6CtYjYGExsB4sfyzRyYwMZDkKnpWZiX07tjm2cv4l\/r0OyUcOIyw8ApGlyuQ8qb2AJ9AsLgKhDufx\/C0pGL8sKZsHh46+Nf8gdh3JMIKQcGqE0MSVRzBg5h6s3pOKsBCAIhFVPAQz\/0rG947gSAp0SGcnpA3LEJAYWKYqvFOQtb8vRHKSo083KAghxc4cxREcEgL6E6B\/IpAHAaezNyWNtxQ5I3B4aUp6JtjAR54aWcQY87ccx62f70D9tzbjghGb0GTkFjz53V5wmCqFJTEpg9EULMcZfYQAABAASURBVEZAYmCxCvFGcRI3\/oWgoCDUatDIOJNd86h1cUOULB2F48eO4KCGlrqi0baDAH0Dji+UjwzhV45An0CJ0GDz5JmRCTSqWhw\/9qoGLlVxV8PSOeLSeXxZ5eKgg3nFrhPZ57RhHQISA+vUhddKsmrRXHAEUWzNuuje\/7nsfDiS6Kobu6BYWDg2r1mJ1YvnZZ\/ThgiQwNLEE8hw9Ouwoe\/R6HQ3YmRYMHo1jQJ9BnuPncQCRzfSsh0nsC\/5JCJCg9C6diQYh2nwe8DV0YgrG4qdjm6lH9Yn87CCxQhIDCxWId4ozs+TxmHRD1PB7qA23fpg1C9r8eaMxRjynxmIq3sR9u\/cjpnjP\/BG1krTzwl8uPgwFm07AXYXDUooh1\/vi8N\/e8Zibt84tKkTiROObqJv\/zyKFacmmU1xbB9xOJCvcPgafnY4jqf3iAW\/GfdYaibGOfwOWw6l+zkVexbf0mLw9ddfo2XLluBSGPbE7zurPhrSD5xtTCdymfIVEFurHuhUXj7vR7z9RK\/CfyrwnWnKyYsEOM+g34w9GPd7klmSIqZkMbPkBCeYrd6dimd+2IeRvzl8UqfK8M3qo3hhzn4z\/LR0eDAuiAkDu5I4I5mOZTqYT0XVl8UIWFoMLMbK74sz7ZO3zSJ13RqUw+31y6BHkyp4+YHbwCGmfm+cDPAaAQrCy3MPoMWoraj\/5ibjFL7knc3o8sUOzMqjy2f62mPoOC4RTgcy43adsAN0LHutkEr4vAlIDM4boRIQAREQAf8n4IEY+L\/RskAEREAERCAnAYlBTh7aEwEREIGAJCAxCMhql9EicHYCOht4BCQGgVfnslgEREAEziAgMTgDiQ6IgAiIQOARkBgEWp3LXhEQARHIg4DEIA8oOiQCIiACgUZAYhBoNS57RUAE7E7AI\/skBh5h00UiIAIiYC8CEgN71aesEQEREAGPCEgMPMKmi0SgaAgoVxHwFgGJgbfIKl0REAER8CMCEgM\/qiwVVQREQAS8RUBi4C2yBU1X8UVABESgCAlIDIoQvrIWAREQAasQkBhYpSZUDhEQAbsTsLR9EgNLV48KJwIiIAK+ISAx8A1n5SICIiACliYgMbB09ahw\/kJA5RQBfycgMfD3GlT5RUAERKAQCEgMCgGikhABERABfycgMThXDeq8CIiACAQAAYlBAFSyTBQBERCBcxGQGJyLkM6LgAjYnYDscxCQGDgg6E8EREAEAp2AxCDQfwGyXwREQAQcBCQGDgj6sy8BWSYCIuAeAYmBe5wUSwREQARsTUBiYOvqlXEiIAIi4B4B\/xUD9+xTLBEQAREQATcISAzcgKQoIiACImB3AhIDu9ew7BMB\/yWgkvuQgMTAh7CVlQiIgAhYlYDEwKo1o3KJgAiIgA8JSAx8CFtZnSagLREQAWsRkBhYqz5UGhEQAREoEgISgyLBrkxFQAREwFoECl8MrGWfSiMCIiACIuAGAYmBG5AURQREQATsTkBiYPcaln0iUPgElKINCUgMbFipMkkEREAECkpAYlBQYoovAiIgAjYkIDGwYaWej0m6VgREIDAJSAwCs95ltQiIgAjkIGArMYi\/uDEaXtdBQQwK5TcQf3EjVIzIQqtqmQpiUGi\/gRwtcJHs5J2pbcRg+fLlWLN1N4rXaqIgBoXyGzheqiqW\/DITdXbMUBCDQvsNzJw5M+\/WuIiP2kYMli1bhhdffFFBDPQb0G\/A8r+BIm7388zeNmKQp3U6KAKBRUDWioDHBCQGHqPThSIgAiJgHwISA\/vUpSwRAREQAY8JSAw8RufbC5WbCIiACHiTgMTAm3SVtgiIgAj4CQGJgZ9UlIopAiJgdwJFa5\/EoGj5K3cREAERsAQBiYElqsE3hWjbti0mTZqEBQsWmDBlyhR06NDBN5krF1sTKFasGF599VVMnjwZ8fHxtrbVrsZJDOxas7nsSkhIQL9+\/RATE4N58+bhl19+QalSpfDEE0+gW7duuWJrt5AJ2Dq5qKgoIwQtWrRAUFCQrW21s3ESAzvX7inbeNfGBj8yMhKjR4\/G008\/jcGDB2P48OE4ceIEOnfujMqVK5+KrS8RcI8Af1d33nknxo0bh+bNmyM4WM2Je+SsGUu1Z816KdRSNW3a1Dy679ixA\/\/973+z0547dy7Wr1+PChUqoHHjxtnHtSEC7hC45ZZbcN9995mnzS1btmD\/\/v3uXKY4FiUgMTjPivGHy2vUqIHw8HBs374dSUlJOYrM\/8QRERFGLHKc0I4InINAVlYWdu\/ejffffx9Dhw5FWlraOa7QaSsTCLZy4VS2wiFQvnx5hIWFYc+ePWckmJ6ebo5VqVLFfOtDBNwlwMEIXbt2xRdffAHn78jdaxXPegQkBtarE6+VKK\/\/sBQI3tGpv9dr2JWw3xMIDAMkBoFRz7JSBERABM5KQGJwVjz2P1mxYkXThZSZmWl\/Y2WhCIhAvgQkBvmisc8JjvJgV1BsbOwZRoWGhppjO3fuNN8B9iFzRUAEThGQGJwCYecvjhhKTU1FtWrVUKZMmRymcqTR8ePHsXnz5hzHtSMCIhBYBCQGAVDfS5YsMY09RwzdeOON2RZzVnLdunWxd+9e\/P7779nHtSECIhB4BGwrBoFXlflbnJGRgRkzZpjhf\/fffz9GjBiBF198Ec8++yyKFy+OadOmYdeuXfknoDMiIAK2JyAxsH0V\/2MgZx5TBPbt24crr7wS1157LVJSUsyEoYkTJ\/4TSZ8iIAIBS0BiEEBVP2vWLNx222246qqrTOCaRJw4FEAIZKqXCNDndOutt4KB217KJley2i1MAhKDwqSptERABETATwlIDPy04lRsERABEShMAhKDwqSptAqLgNIRARHwMQGJgY+BKzsREAERsCIBiYEVa0VlEgEREAEfE\/C5GPjYPmUnAiIgAiLgBgGJgRuQFEUEREAE7E5AYmD3GnbDvldffRW\/\/fZbnmHhwoX46aef8N5774FLV7iRXKFGGTduHH799VfcfvvtJt1HH33UlJNlNgcK+HH11Vebl7fHx8cX8MpzR2cZWVaW+dyxT8do164dxowZYzizHsj8xx9\/xFtvvXUGc0\/zOJ2bL7aUhz8SkBj4Y615qcxc2fTYsWNwDcnJyeBrMZs0aYK3334bXM\/IS9l7PVnawCU4ateu7fW83MkgKirKiOzgwYNRr14989rItWvXYsOGDeDLhjhTnK+U5EQud9JTHBE4HwISg\/OhZ7NrFy1ahNatW58RuJ7Rjh07ULZsWXDWclGazSeUZs2a4amnnipwMUJCQsBQ4Au9cAFXj33jjTdAgeLb5gYNGgQuItirVy\/07NkTnTp1wrx581CiRAn07t3bzBj3QjGUpAhkEwjO3tKGCORDYPXq1eDaRmlpaYiLi4M3uljyydq2h7t27Wq6gA4dOoR3330X\/\/d\/\/5fDVq4b9fLLL2P9+vVGhLt06ZLjvHZEoLAJSAwKm6hN02PjRNPYZcTuDWffNRe\/Y+BdLPvL33zzTZQsWZJR0aFDB3z11VfmDpd94XPnzjXdInn5Hpo2bWr6zZkG43IdpYEDB5p0XD\/y8xnwvQz0I9C\/wetZHubNMvB6XsduLpaNS3lPmDAB33zzTbawVa5c2azk6rx+wYIFZjXXe+65B8WKFWMS2YH7LNt3330H9u8zr08\/\/RR8a1x2pLNs8Ho+3fDFQlw6nFzyin748GHjRzh69CgYt1KlSnlFM8fIlE9NzvKTAbd5jOdMpFMf9JvQR+FkzfJPnToVuW3lU4mrnWdL81TS+vJjAhIDP648Xxa9evXqpkFiw+S63HWDBg3QuHFjbN++HVwRld1J9DmwEfnXv\/4Fvl2Nx9esWQNey7hslBMSErKLz+3nn38eF154IY4cOQLGTU9Pxy233AJ3+vfZ2LHL5ZprrkFQUJC5m+ab25j3E088gW7duoH77IvnS34obOvWrcPff\/8NvtiH17PRbNWqVfb1mzZtQpSjT79v375GJNiAs8D8Hj58uFmQLTIyEhs3bsTWrVtRq1Yt3HHHHYYR450tkBmFgz6aFStWnC0qvvjiC7Rp0waPPPIIdu\/enWdc8iNTsqU95EfbKCDshho2bBgodryYcZ9++mnUqVPH1Bfjss6io6PBLqqHHnqI0YwADh061NgZFhZm\/Bj0Z3A5dKb50ksvZQupuUAffk8gWwz83hIZ4BUCvBtlw962bVuT\/vLly3M0Smwoxo4dizvvvBPsyuBTAhsvxmfD+84775gGhf3eN998M3g3zbvzu+++27x1jX3n3I5yNLzsKmEcZ9z58+ebxtlkfJaPBx98EFWrVjUictddd5k+9zscDfOUKVOMI5aiwjt4OmMpMrzjZgNJv8P+\/ftNQ8vrV6xYYcrKPnuWiULC\/nzexTMNFoHfdOwyDTaWjMfA7aSkJLfKS98LG2qKQWJiIpM9r0A\/Tm5+LBOfhvjiIgpB8+bNTR433HCDETnWA+uLrCmWfLJhQ0+h4hPBZZddhksvvdQIxoABA0AmFAtypdCULl0afJozierDFgQkBraoxsIxgnfW7ApwDd9++61p5Nk9xLvIUaNG5ciMd\/KLFy\/OcYyNJxt8OqS\/\/vrr7HNsbHinyycF+h54J1u\/fn3zOk42yhQVxuEF\/GZXBo9zP7\/QsGFDXHDBBeCoJ6bt+tTCriDuh4eH5\/uEwcaPTx\/su2d+bOSdefENcXMdXVtsuFu0aGEOs8wUQHat8Jw56Pjg9i+\/\/IKsrCzH3tn\/ypcvD6Zx9ljunSVHpsdyT3V09ZCb88o\/\/vgDPM59p+Oco5SCgoIQExNjnNM8x0D21113HfgkxCcnxmcgO4oJ4zAwPQoNBd+1bnlOwb8JSAz8u\/4KtfS8U2UXj2s4ePAgeMfMbogHHnggu3FxZszGgd0vzn1+16xZk1+m24cNrGvgMMpSpUqZ4arsWqlRowbY4LAxZjeEufDUB52n7N45tZvnF\/Nidw3LwTtW10gUAjpqOTKHTx2u55zb7C7h9SzDww8\/bPwWruWlsGVmZhp\/ALud2DCSE7uRnGk4v1n+EydOOHfz\/Wa3DJ9Q8o1QgBPbtm0DG2eOROJ7BNgNxCcCzlGYPn16LhEEli5dCj6x8Unh+++\/BwWTT37sKnPNlt1oWx3dX3xyGzJkiHmio6ObPhg+ObjG1bY9CEgM7FGPhWIF7+RzDy1t37492A3Du0DXu05nhrwTzus4z7PrhXf+uQPFgHedfOUm72rPdpfMrhemlV9gOjzHJwM2jNz2JLCB41j\/3GWlWDEP+gq4TeHIL30+8Zw8eTK\/09nHKbC8+6bdFJjsEx5usLuGT0V0iHMEUvfu3c3b7GgT83FNli8zon+FQkmb4uPjzZMfnwz4+lN27zE+uf\/73\/82zn8KF7u2mA\/naVBEXnnlFdPdxLgK9iAgMbBHPVrOCt49f\/TRR+CddX6BTlt2AzFufgaweyq\/czzubHzZSLPLhMc8CbyrZkOYX1kDhZlQAAAFMklEQVQ58YtiSdHJL32WIb9zrsf5BMEnHooB++Zdz+XeprOWjfT48ePh7KpyjcPGnL4PftOZzb5\/PhlwVvP1119vHOeu8bnNYcL0fdAmxl+5cqVxpFeoUAH9+vVDo0aNGM28F5tpMx06nTnCi+WmiLBLsX\/\/\/iaePuxBQGJgj3q0lBUc9cKGjg7I3AVjdwQbNzow2eWwZcsW023BPmw2fK7x2SXD4Hos9za7a9hA06HJJxHX82y0KEizZ89Gjx49XE9lb3MUFLtN2BDSH5B94tTGk08+iblz\/xkSyycg3lHTNvoaTkXJ\/qJt5xIvZ2R2WzFf5ulsfJ3nXL87duxo+veZLht713Pc5t062bHriQ336NGjTVcQu80oEPTdMB4Dn0IoKmzU6R9gPTE+u\/\/oeKczm4JGHwody+TGriHaTQYc8UUB+eyzz8CuMz4pMV0FexCQGNijHi1lBcfos3uCzl02Ms7CsXFmI8PGi45njrGnk5aNHEfDcEQSvxnfGZdDMLmfX1i1apUZIsqupz59+uTourjtttuMc5ndHJw4x6cIBjqE2UXFNJ35sxFk\/q7ik5CQgGuvvdaMSGI+jO+0jY0wxYzHGLhPpyq7lLh\/rsC7c\/o42P1CPwrH\/rtewy4e9tUnJCSYZSpmzpxp7tRd47hu0x4KmvMYr+cwUVd72NgfOHDAjOJi9x\/jOONz1Bj9JmTFpzU+KQUFBZmJcRyB5IzHemHXHh3R7O5yHte3\/xOQGPh\/HVrOAjouOeGJDQb9DezLplOWI5PY6HEsPId98i6bd53sr2Z\/O4dsfvnll2DXBeOyq4Pnz2Ygz48cORK8M2Z\/v\/P6iRMnGl9HUFCQmbi1bNkycJglneNszDi0lJPUuP3xxx+b7hRe\/\/nnn2PcuHHg3S\/vhClOdGTTZ8Jy0DYOeWVDynkUzIdx2Q9frlw5sDFlvHMF9sm\/+OKLoKOWDTH74Jk2OTE9btN+pjNjxgywXNzOHShmZEc7OOGPZWfgNVdccYUZZcUnGaeoTp48GXTW04HMOiBr5keHM9OgQHOk1Jw5c8wTBp+46CegnSwbr2G5+OTBJ7zc5dG+Fwl4OWmJgZcBB2rydGS+9tprZjIaGxk2tGxY2F\/+3HPPwdm4kg+HprI7hiNdeIfLyWfsFmGDxHkNjHO2wMaacwI4l4B3rryeXUYUm9dffx1sJHk9HczsIqEgsMuEXT28c2YenNT1888\/g08OHGHEkU7sfqKQsR+djR\/TYHjhhReMYLFRpZ+CE\/LY5cIuGHb9MI47gV1kHMrpFCOO3CEndtPwepaLgsO5GxQ9HssdeAdPUeOwX9rOrip239BW1gFFgU5+jrritXyy4ZwIxidjsuI5ihOd0BRAZ158YqH95EU7WTbWIX0MjMeuI6apYA8CEgN71ON5WcG+ZjpO+e1uQmzMW7ZsaSYj5XcNu0I4SYnxmD6\/2U3E\/vLc17BBp+OT3SKMS6clR7Nw2COvY368hk5nns9dVjasjMvreJ4OTg4rZRl4nTN88sknZkYv43A4JhtcnqNwsPFjVw\/vmhl4ng0xu7wYxxnYWI4dO9Ys2nfVVVfBmRfvnDkaixO0nHHP9e1Mi11atJPlYqAd7OahULqmQQ6M55oHnw7Ilcd5Lb\/vvfdecNQP+\/xpi6uzN3d82sCJa5yU52ory0b7yYFxmDbrJ69yuZZR2\/5JQGLgn\/WmUtuKgIwRgaInIDEo+jpQCURABESgyAlIDIq8ClQAERABESh6AhID79aBUhcBERABvyDw\/wAAAP\/\/qlFumwAAAAZJREFUAwCuJdEzAqMUGwAAAABJRU5ErkJggg==","height":71,"width":95}}
%---
%[output:77ab748c]
%   data: {"dataType":"text","outputData":{"text":"Precision:\n","truncated":false}}
%---
%[output:4fbb9376]
%   data: {"dataType":"text","outputData":{"text":"    0.9468\n\n","truncated":false}}
%---
%[output:19be4199]
%   data: {"dataType":"text","outputData":{"text":"Recall:\n","truncated":false}}
%---
%[output:3ce8b511]
%   data: {"dataType":"text","outputData":{"text":"    0.9368\n\n","truncated":false}}
%---
