import data_processing_utils as dp_utils
from prophet import Prophet
from xgboost import XGBRegressor
import pandas as pd


# Objetivo: Utilizar o modelo Prophet para previsão de séries temporais de potência elétrica.
class prophet_forecaster:
    """Wrapper for Prophet base model with data processing methods to format accordingly
    """
    # def __init__(self, target, external_regressors, model_params):
    #     self.target = target
    #     self.external_regressors = external_regressors

    #     self.base_model = Prophet(**model_params)
    #     if external_regressors:
    #         for regressor in external_regressors:
    #             self.base_model.add_regressor(regressor)

    def __init__(self, target, external_regressors, model_params, holidays=None): # inicia a classe (alvo da precisão, ...)
        self.target = target
        self.external_regressors = external_regressors # (Regressoras externas para o modelo)

        self.base_model = Prophet(**model_params, holidays=holidays) #  Instância do modelo Prophet com parâmetros fornecidos e feriados opcionais.
        if external_regressors:
            for regressor in external_regressors:
                self.base_model.add_regressor(regressor) # Adiciona regressoras externas ao modelo Prophet, se houver.

    def __preprocess_series(self, df): # Método para pré-processar a série temporal
        df = df.copy()                 # Cria uma cópia do DataFrame.
        df = dp_utils.select_price_target(df, self.target) # Seleciona o alvo de preço
        df = dp_utils.format_for_prophet(df, self.target) # Formata o DataFrame para ser compatível com o Prophet.
        # O Profet precisa de regressores externos sem NANs, então use ambos os métodos de preenchimento para garantir que não haja nans em nenhum ponto
        # Preenche valores nulos nas regressoras externas com o método forward fill (ffill) e backward fill (bfill)
        # df.loc[:, self.external_regressors] = df.loc[:, self.external_regressors].ffill()
        # df.loc[:, self.external_regressors] = df.loc[:, self.external_regressors].bfill()
        return df
    
    def fit(self, past_data): # Ajusta o modelo Prophet aos dados históricos pré-processados. São fornecidos os dados historicos das coleções
        self.base_model.fit(self.__preprocess_series(past_data))

    def predict(self, future_data): # Faz previsões usando o modelo Prophet com os dados preditivos pré-processados. São fornecidos os dados preditivos das coleções
        return self.base_model.predict(self.__preprocess_series(future_data))
    



# Objetivo: Utilizar o modelo XGBoost para previsão de séries temporais de potência elétrica.
class XGB_forecaster:
    """Wrapper for XGB base model with data processing methods to format accordingly
    """
    def __init__(self, target, external_regressors, model_params): # inicia a classe (alvo da previsão, ...)
        self.target = target                            
        self.external_regressors = external_regressors # Regressoras externas para o modelo.
        self.base_model = XGBRegressor(**model_params) # Instância do modelo XGBRegressor com parâmetros fornecido

    def __preprocess_series(self, df): # Método para pré-processar a série temporal
        df = df.copy()                 # Cria uma cópia do DataFrame.
        df = dp_utils.select_price_target(df, self.target) # Seleciona o alvo de potência.
        df = df.loc[:, df.columns.isin(self.external_regressors + [self.target])] # Filtra colunas que estão nas regressoras externas e no alvo
        df = dp_utils.add_time_features(df) # Adiciona características de tempo ao DataFrame.
        return df
    
    # XGB does not have support for error bands in regression, so add custom function for this
    def __add_forecast_bounds(self, df): # Método para adicionar intervalos de previsão
        df = df.copy() # Cria uma cópia do DataFrame.
        # Temporary error to plot error bands (need to change in the future)
        fixed_error = 10 # Adiciona um erro fixo para criar intervalos de previsão, superior e inferior (yhat_upper e yhat_lower).
        df['yhat_upper'] = df['yhat'] + fixed_error
        df['yhat_lower'] = df['yhat'] - fixed_error
        return df
    
    def fit(self, past_data): # Ajusta o modelo XGBRegressor aos dados historicos pré-processados. São fornecidos os dados historicos das coleções
        data = self.__preprocess_series(past_data) # Pré-processa os dados.
        data = data.loc[~data[self.target].isnull()] # Remove linhas onde o alvo é nulo.
        y = data[self.target] # Separa o alvo (y) e as características (X).
        X = data.loc[:, ~data.columns.isin([self.target])]
        self.base_model.fit(X, y) # Ajusta o modelo XGBRegressor.

    def predict(self, future_data): # Faz previsões usando o modelo XGBRegressor com os dados preditivos pré-processados. São fornecidos os dados preditivos das coleções
        data = self.__preprocess_series(future_data).drop(columns=self.target) # Pré-processa os dados preditivos e remove a coluna alvo.
        predictions = pd.DataFrame() # Cria um DataFrame de previsões.
        # mesmo formato do profet para facilitar a plotagem entre os dois modelos
        predictions['yhat'] = self.base_model.predict(data) # Adiciona a previsão (yhat) e a data (ds).
        predictions['ds'] = data.index
        predictions = self.__add_forecast_bounds(predictions) # Adiciona intervalos de previsão.
        return predictions # Retorna o DataFrame de previsões.
    
"""RESUMO: São utilizados os dados históricos para ajustar (treinar) os modelos Prophet e XGBoost. 
OS dados preditivos de meteorologia e DLR para prever a potência elétrica futura. 
Os métodos de pré-processamento garantem que os dados estejam no formato correto para cada modelo, 
e os métodos de previsão retornam as estimativas de potência elétrica futura."""